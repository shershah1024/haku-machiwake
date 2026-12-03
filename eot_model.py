"""Audio-only end-of-turn (EOT) detector on the EmbeddingGemma 2 audio tower.

Self-contained: needs only numpy, torch and safetensors (no transformers).

The model hears the last <= 8 s of the user's audio, ending at the moment you ask
(for example 200 ms into a pause), and returns P(the user has finished their turn).
It never sees text, so it does not wait for a transcript.

    from eot_model import EOTModel
    m = EOTModel.from_pretrained(".")          # folder with model.safetensors + config.json
    p = m.predict(wav_16k_mono_float32)        # float in [0, 1]

The same fixed-shape forward (8 s window, 800 log-mel frames, 200 tower frames,
right-padded with masks) is exported to ONNX and Core ML, so all three formats take
the same five inputs made by `preprocess()`.
"""
import json
import math
import os
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

D, NH, CHUNK, LEFT, KER = 1024, 8, 12, 13, 5
N_LAYERS = 4            # layers 0..3 of the EG2 audio tower (2.56 s causal receptive field)
S = 8.0                 # pre-scale inside norms (keeps FP16 in range; exact in FP32)


from eot_preprocess import SR, NMEL, T, MAX_SAMPLES, slow_agc, frame_scalars, log_mel, preprocess, INPUT_NAMES  # noqa: F401


# ----------------------------------------------------------------------------- model (torch)

class _CLinear(nn.Module):  # Gemma 4 "clippable" linear
    def __init__(self, i, o):
        super().__init__()
        self.linear = nn.Linear(i, o, bias=False)
        for k in ("input_min", "input_max", "output_min", "output_max"):
            self.register_buffer(k, torch.tensor(0.0))

    def forward(self, x):
        return torch.clamp(F.linear(torch.clamp(x, self.input_min, self.input_max), self.linear.weight),
                           self.output_min, self.output_max)


class _Norm(nn.Module):  # RMSNorm, weight only
    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x, eps=1e-6):
        y = x / S
        return y * torch.rsqrt((y * y).mean(-1, keepdim=True) + eps / (S * S)) * self.weight


def _ln(m: nn.LayerNorm, x):
    y = x / S
    mu = y.mean(-1, keepdim=True)
    v = ((y - mu) ** 2).mean(-1, keepdim=True)
    out = (y - mu) * torch.rsqrt(v + m.eps / (S * S)) * m.weight
    return out + m.bias if m.bias is not None else out


class _FFW(nn.Module):
    def __init__(self):
        super().__init__()
        self.ffw_layer_1, self.ffw_layer_2 = _CLinear(D, 4 * D), _CLinear(4 * D, D)
        self.pre_layer_norm, self.post_layer_norm = _Norm(D), _Norm(D)

    def forward(self, x):
        return x + 0.5 * self.post_layer_norm(self.ffw_layer_2(F.silu(self.ffw_layer_1(self.pre_layer_norm(x)))))


class _Attn(nn.Module):
    def __init__(self):
        super().__init__()
        self.hd = D // NH
        self.q_scale = (self.hd ** -0.5) / math.log(2)
        self.k_scale = math.log(1 + math.e) / math.log(2)
        self.ctx = CHUNK + LEFT - 1
        self.q_proj, self.k_proj, self.v_proj, self.post = (_CLinear(D, D) for _ in range(4))
        self.relative_k_proj = nn.Linear(D, D, bias=False)
        self.per_dim_scale = nn.Parameter(torch.zeros(self.hd))


class _LConv(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_start, self.linear_end = _CLinear(D, 2 * D), _CLinear(D, D)
        self.depthwise_conv1d = nn.Conv1d(D, D, KER, groups=D, bias=False)
        self.pre_layer_norm, self.conv_norm = _Norm(D), _Norm(D)

    def forward(self, x):
        h = F.glu(self.linear_start(self.pre_layer_norm(x)), dim=-1).transpose(1, 2)
        h = F.conv1d(F.pad(h, (KER - 1, 0)), self.depthwise_conv1d.weight, groups=D).transpose(1, 2)
        return x + self.linear_end(F.silu(self.conv_norm(h)))


class _Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.feed_forward1, self.feed_forward2 = _FFW(), _FFW()
        self.self_attn, self.lconv1d = _Attn(), _LConv()
        self.norm_pre_attn, self.norm_post_attn, self.norm_out = _Norm(D), _Norm(D), _Norm(D)


class _Sub(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, 2, 1, bias=False)
        self.norm = nn.LayerNorm(cout, eps=1e-6, bias=False)


class _Head(nn.Module):
    """202k-parameter EOT head over a learned mix of tower layers 1-3 + 4 scalars."""
    def __init__(self, proj=128, hid=128):
        super().__init__()
        self.early_w = nn.Parameter(torch.zeros(3))
        self.early_proj = nn.Sequential(nn.LayerNorm(D), nn.Identity(), nn.Linear(D, proj))
        self.fuse = nn.Sequential(nn.Linear(proj + 4, hid))
        self.conv1, self.conv2 = _CausalBlock(hid, 1), _CausalBlock(hid, 2)
        self.attn_score = nn.Linear(hid, 1)
        self.out_norm = nn.LayerNorm(hid * 2)
        self.classifier = nn.Sequential(nn.Linear(hid * 2, 64), nn.Identity(), nn.Identity(), nn.Linear(64, 1))


class _CausalBlock(nn.Module):
    def __init__(self, dim, dilation, k=5):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.dw = nn.Conv1d(dim, dim, k, dilation=dilation, groups=dim)
        self.pw = nn.Conv1d(dim, dim, 1)
        self.norm = nn.LayerNorm(dim)

    def forward(self, h):
        r = F.pad(_ln(self.norm, h).transpose(1, 2), (self.pad, 0))
        return h + self.pw(F.gelu(self.dw(r))).transpose(1, 2)


class EOTModel(nn.Module):
    """Fixed-shape (8 s) EOT model. forward(5 inputs, batch B) -> (logit [B], prob [B])."""

    def __init__(self, config: dict = None):
        super().__init__()
        self.config = config or {}
        self.subsample_conv_projection = nn.Module()
        sc = self.subsample_conv_projection
        sc.layer0, sc.layer1 = _Sub(1, 128), _Sub(128, 32)
        sc.input_proj_linear = nn.Linear(32 * 32, D, bias=False)
        self.layers = nn.ModuleList([_Layer() for _ in range(N_LAYERS)])
        self.head = _Head()
        self.register_buffer("mel_window", torch.zeros(320))
        self.register_buffer("mel_filters", torch.zeros(257, 128))
        inv = torch.exp(torch.arange(D // 2) * -(math.log(10000.0) / (D // 2 - 1)))
        ctx = CHUNK + LEFT - 1
        tt = torch.arange(ctx // 2, -1, -1)[:, None] * inv[None]
        self.register_buffer("pos", torch.cat([torch.sin(tt), torch.cos(tt)], -1), persistent=False)
        # fixed chunked-attention gather indices for T frames
        self.nb = -(-T // CHUNK)
        self.ctx = ctx
        self.pos_len = ctx // 2 + 1
        self.pad_q = self.nb * CHUNK - T
        self.pad_r = self.nb * CHUNK + ctx - T
        kv = (torch.arange(self.nb) * CHUNK - (LEFT - 1)).view(self.nb, 1) + torch.arange(ctx)
        self.register_buffer("kv_idx", (kv + (LEFT - 1)).reshape(-1).long(), persistent=False)
        q = torch.arange(self.nb * CHUNK).view(self.nb, CHUNK, 1)
        d = q - kv[:, None, :]
        self.register_buffer("win", ((d >= 0) & (d < LEFT - 1) & (kv[:, None, :] >= 0) & (kv[:, None, :] < T)).float(),
                             persistent=False)

    # -- chunked local self-attention (12-frame blocks, 12 frames of left context, no look-ahead)
    def _context(self, x):
        xp = F.pad(x, (0, 0, 0, 0, LEFT - 1, self.pad_r))
        return xp.index_select(1, self.kv_idx).view(x.shape[0], self.nb, self.ctx, NH, D // NH)

    def _attn(self, a: _Attn, x, neg):
        hd = D // NH
        B = x.shape[0]
        sh = (B, T, NH, hd)
        q = a.q_proj(x).view(sh) * (a.q_scale * F.softplus(a.per_dim_scale))
        k = a.k_proj(x).view(sh) * a.k_scale
        v = a.v_proj(x).view(sh)
        q = F.pad(q, (0, 0, 0, 0, 0, self.pad_q)).view(B, self.nb, CHUNK, NH, hd)
        k, v = self._context(k), self._context(v)
        rk = F.linear(self.pos, a.relative_k_proj.weight).view(self.pos_len, NH, hd)
        qp = q.permute(0, 3, 1, 2, 4)
        ac = qp @ k.permute(0, 3, 1, 4, 2)
        bd = (qp.reshape(B, NH, self.nb * CHUNK, hd) @ rk.permute(1, 2, 0)).reshape(B, NH, self.nb, CHUNK, self.pos_len)
        bd = F.pad(bd, (0, self.ctx + 1 - self.pos_len)).view(B, NH, self.nb, CHUNK * (self.ctx + 1))[..., :CHUNK * self.ctx]
        bd = bd.view(B, NH, self.nb, CHUNK, self.ctx)
        w = torch.tanh((ac + bd) / 50.0) * 50.0 + neg
        o = (torch.softmax(w, -1) @ v.permute(0, 3, 1, 2, 4)).permute(0, 2, 3, 1, 4).reshape(B, self.nb * CHUNK, D)[:, :T]
        return a.post(o)

    def forward(self, input_features, feature_mask, scalars, valid_mask, tail_weight):
        sc = self.subsample_conv_projection
        x = F.conv2d(input_features[:, None] * feature_mask[:, None, :, None], sc.layer0.conv.weight, stride=2, padding=1)
        x = F.relu(_ln(sc.layer0.norm, x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2))
        m1 = feature_mask[:, ::2]
        x = F.conv2d(x * m1[:, None, :, None], sc.layer1.conv.weight, stride=2, padding=1)
        x = F.relu(_ln(sc.layer1.norm, x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2))
        m2 = m1[:, ::2]
        x = F.linear(x.permute(0, 2, 3, 1).reshape(x.shape[0], T, -1), sc.input_proj_linear.weight)
        vk = F.pad(m2, (LEFT - 1, self.pad_r)).index_select(1, self.kv_idx).view(-1, 1, self.nb, 1, self.ctx)
        neg = (1.0 - self.win[None, None] * vk) * -1e4
        taps = []
        for i, l in enumerate(self.layers):
            x = l.feed_forward1(x)
            x = x + l.norm_post_attn(self._attn(l.self_attn, l.norm_pre_attn(x), neg))
            x = l.norm_out(l.feed_forward2(l.lconv1d(x)))
            if i >= 1:
                taps.append(x)
        h_ = self.head
        w = torch.softmax(h_.early_w, dim=0)
        e = w[0] * taps[0] + w[1] * taps[1] + w[2] * taps[2]
        e = F.linear(_ln(h_.early_proj[0], e), h_.early_proj[2].weight, h_.early_proj[2].bias)
        h = F.gelu(F.linear(torch.cat([scalars, e], dim=-1), h_.fuse[0].weight, h_.fuse[0].bias))
        h = h_.conv2(h_.conv1(h))
        att = F.linear(h, h_.attn_score.weight, h_.attn_score.bias).squeeze(-1) + (1.0 - valid_mask) * -1e4
        p_att = torch.bmm(torch.softmax(att, -1).unsqueeze(1), h).squeeze(1)
        p_tail = torch.bmm(tail_weight.unsqueeze(1), h).squeeze(1)
        z = _ln(h_.out_norm, torch.cat([p_att, p_tail], dim=-1))
        z = F.gelu(F.linear(z, h_.classifier[0].weight, h_.classifier[0].bias))
        logit = F.linear(z, h_.classifier[3].weight, h_.classifier[3].bias).squeeze(-1)
        return logit, torch.sigmoid(logit)

    # -- convenience
    @classmethod
    def from_pretrained(cls, path: str, device: str = "cpu") -> "EOTModel":
        from safetensors.torch import load_file
        with open(os.path.join(path, "config.json")) as f:
            cfg = json.load(f)
        m = cls(cfg)
        sd = {k: v.float() for k, v in load_file(os.path.join(path, "model.safetensors")).items()}
        missing, unexpected = m.load_state_dict(sd, strict=False)
        missing = [k for k in missing if k not in ("pos", "kv_idx", "win")]
        if missing or unexpected:
            raise RuntimeError(f"weights mismatch: missing={missing} unexpected={unexpected}")
        return m.eval().to(device)

    def inputs(self, wav: np.ndarray) -> Dict[str, np.ndarray]:
        return preprocess(wav, self.mel_window.cpu().numpy(), self.mel_filters.cpu().numpy())

    @torch.no_grad()
    def predict(self, wav: np.ndarray) -> float:
        """P(end of turn) for 16 kHz mono float32 audio ending now (uses the last 8 s)."""
        dev = self.mel_window.device
        x = {k: torch.from_numpy(v).to(dev) for k, v in self.inputs(wav).items()}
        _, p = self(*(x[k] for k in INPUT_NAMES))
        return float(p[0])

    @torch.no_grad()
    def predict_batch(self, wavs) -> np.ndarray:
        """P(end of turn) for a list of 16 kHz clips (each scored on its own last 8 s)."""
        dev = self.mel_window.device
        xs = [self.inputs(w) for w in wavs]
        x = {k: torch.from_numpy(np.concatenate([d[k] for d in xs])).to(dev) for k in INPUT_NAMES}
        _, p = self(*(x[k] for k in INPUT_NAMES))
        return p.float().cpu().numpy()

    @property
    def threshold(self) -> float:
        return float(self.config.get("threshold", 0.5))
