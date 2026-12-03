"""Numpy-only preprocessing for the audio end-of-turn model (shared by PyTorch, ONNX and Core ML).

preprocess(wav_16k_mono_float32, mel_window, mel_filters) -> dict of the five fixed-shape model inputs.
mel_window [320] and mel_filters [257, 128] ship in mel.npz (also stored in model.safetensors).
"""
from typing import Dict

import numpy as np

SR = 16000
NMEL = 800              # 8 s of 10 ms log-mel frames
T = NMEL // 4           # 200 tower frames (40 ms each)
MAX_SAMPLES = NMEL * 160


# ----------------------------------------------------------------------------- preprocessing (numpy)

def slow_agc(wav: np.ndarray, target_dbfs: float = -23.0, rate_db_per_s: float = 6.0,
             max_gain_db: float = 30.0) -> np.ndarray:
    """Slow automatic gain control (10 ms blocks), as used in training."""
    hop = 160
    n = len(wav) // hop
    if n < 1:
        return wav.astype(np.float32).copy()
    frames = wav[:n * hop].reshape(n, hop)
    dbs = 20.0 * np.log10(np.sqrt(np.mean(frames * frames, axis=1) + 1e-10) + 1e-10)
    gains = np.empty(n, dtype=np.float32)
    g = 0.0
    up = rate_db_per_s * 0.01
    dn = up * 2.0
    for i in range(n):
        db = float(dbs[i])
        if db > -52.0:
            want = min(max(target_dbfs - db, 0.0), max_gain_db)
            if want > g:
                g = want if (want - g) < up else g + up
            else:
                g = want if (g - want) < dn else g - dn
        gains[i] = g
    lin = np.power(10.0, gains / 20.0, dtype=np.float32)
    out = wav.astype(np.float32).copy()
    out[:n * hop] = (frames * lin[:, None]).reshape(-1)
    if len(wav) > n * hop:
        out[n * hop:] *= lin[-1]
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def frame_scalars(raw: np.ndarray, n_frames: int) -> np.ndarray:
    """4 loudness/pause scalars per 40 ms frame, from the audio before AGC."""
    hop = 640
    feats = np.zeros((n_frames, 4), dtype=np.float32)
    if n_frames <= 0:
        return feats
    n_av = min(n_frames, len(raw) // hop)
    rms = np.zeros(n_frames, dtype=np.float32)
    if n_av > 0:
        seg = raw[:n_av * hop].reshape(n_av, hop)
        rms[:n_av] = np.sqrt(np.mean(seg * seg, axis=1) + 1e-10)
    if n_av < n_frames and n_av * hop < len(raw):
        tail = raw[n_av * hop:]
        rms[n_av] = float(np.sqrt(np.mean(tail * tail) + 1e-10))
    lr = np.log10(rms + 1e-6).astype(np.float32)
    quiet = max(float(np.percentile(lr, 90)) - 1.2, -3.8)
    feats[:, 0] = (lr + 2.5) / 1.5
    feats[1:, 1] = lr[1:] - lr[:-1]
    feats[:, 3] = np.clip((lr - quiet) / 1.5, -1.0, 2.0)
    q = 0
    for t in range(n_frames):
        q = q + 1 if lr[t] < quiet else 0
        feats[t, 2] = min(q * 0.04, 2.0)
    return feats


def log_mel(wav: np.ndarray, window: np.ndarray, filters: np.ndarray):
    """EG2 log-mel (20 ms frames, 10 ms hop, 512-point FFT, 128 bins). Returns (feats [n,128], mask [n])."""
    frame, hop, nfft = 320, 160, 512
    L = len(wav)
    x = np.concatenate([np.zeros(frame // 2, np.float32), wav.astype(np.float32)])
    n = max(0, (len(x) - (frame + 1)) // hop + 1)
    if n == 0:
        return np.zeros((0, 128), np.float32), np.zeros(0, bool)
    idx = np.arange(n)[:, None] * hop + np.arange(frame)[None, :]
    fr = x[idx] * window[None, :]
    spec = np.abs(np.fft.rfft(fr.astype(np.float64), n=nfft)).astype(np.float32)
    lm = np.log(spec @ filters + 1e-3).astype(np.float32)
    mask = (np.arange(n) * hop + frame // 2) < L   # = am[i*hop + frame] after the left pad
    return lm * mask[:, None], mask


def preprocess(wav: np.ndarray, window: np.ndarray, filters: np.ndarray) -> Dict[str, np.ndarray]:
    """16 kHz mono float32 audio -> the five fixed-shape model inputs (batch 1)."""
    wav = np.asarray(wav, dtype=np.float32).reshape(-1)
    if len(wav) > MAX_SAMPLES:
        wav = wav[-MAX_SAMPLES:]          # keep the most recent 8 s
    agc = slow_agc(wav)
    lm, mk = log_mel(agc, window, filters)
    lm, mk = lm[:NMEL], mk[:NMEL]
    feats = np.zeros((1, NMEL, 128), np.float32)
    fmask = np.zeros((1, NMEL), np.float32)
    feats[0, :len(lm)] = lm
    fmask[0, :len(mk)] = mk
    n_frames = int(min(max((int(mk.sum()) + 3) // 4, 1), T))
    nt = max(1, min(T, (len(wav) // 160 + 3) // 4))
    sc = frame_scalars(wav, nt)
    scalars = np.zeros((1, T, 4), np.float32)
    scalars[0, :nt] = sc
    valid = np.zeros((1, T), np.float32)
    valid[0, :n_frames] = 1.0
    tail = np.zeros((1, T), np.float32)
    t0 = max(0, n_frames - 4)
    tail[0, t0:n_frames] = 1.0 / (n_frames - t0)
    return {"input_features": feats, "feature_mask": fmask, "scalars": scalars,
            "valid_mask": valid, "tail_weight": tail}


INPUT_NAMES = ["input_features", "feature_mask", "scalars", "valid_mask", "tail_weight"]


