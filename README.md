# Haku Machiwake (待ち分け): audio-only end-of-turn detection

Haku Machiwake is an audio-only, on-device end-of-turn detection model. Input: the last 8 s of 16 kHz mono audio, scored 200 ms into a pause; no transcript or ASR. Output: an end-of-turn probability. It is 4 Conformer layers from EmbeddingGemma 2's audio tower plus a 202k-parameter head (94 MB as int8, 205 MB as safetensors). It ships for PyTorch, ONNX and Core ML (int8, Apple Neural Engine). Trained on 23 languages, benchmarked on 14; Apache-2.0.

**Haku Machiwake beats the other small open audio-only end-of-turn models:** fewer false cut-offs than Smart Turn v3.2 and Inworld SAVA in all 14 eot-bench languages (mean 28.3% vs 40.6% and 37.2% at a 300 ms budget), and fewer than p99lab turn-1-mini on English overall (36.5% vs 39.6%). Full results, including where turn-1-mini is still slightly ahead, are below.

*Machiwake* (待ち分け) means "telling when to wait". This is version 2; "v1" in the tables is our earlier, unreleased checkpoint. v2 adds real two-party dialogue (phone calls and meetings) and telephone and noise-floor augmentation.

On LiveKit's public [eot-bench](https://github.com/livekit/eot-bench) (official protocol, 14 languages, 16,230 real pauses), compared with the other small open audio-only models:

| False cut-offs at a 300 ms latency budget (lower is better) | **This model (v2)** | v1 | Smart Turn v3.2 | Inworld SAVA | p99lab turn-1-mini |
|---|---:|---:|---:|---:|---:|
| Mean over the 14 languages | **28.3%** | 36.5% | 40.6% | 37.2% | (English only) |
| English (n = 3,902 pauses) | **36.5%** | 40.3% | 46.8% | 43.0% | 39.6% |
| English, general cohort (400 turns, 850 pauses scored as holds) | 23.5% | 29.4% | 35.2% | 37.0% | **22.6%** |
| Languages where it is lowest of the multilingual models | **14 / 14** | – | 0 / 14 | 0 / 14 | – |
| Size | 94 MB int8 | 94 MB int8 | 8 MB | 51 MB | 5.4 MB |

At 600 ms the 14-language mean is 10.7% (v1 12.7%, SAVA 13.0%, Smart Turn 13.9%). Per-language tables, the four leaderboard operating points, English cohorts and AUCs are in `EVAL.md`. Competitor numbers are LiveKit's committed leaderboard runs; ours were scored with the same harness at the same dataset revision, with the span set and every scoring point checked identical. eot-bench was used once, after the checkpoint was chosen on a separate dev set.

## What ships

| File | Format | Size | Parity vs the PyTorch reference (40 clips) |
|---|---|---:|---|
| `model.safetensors` + `eot_model.py` | PyTorch (bf16/fp16 weights, run in fp32) | 205 MB | reference (`parity_ref_pytorch.json`) |
| `onnx/eot_model.onnx` | ONNX fp32, opset 17, dynamic batch | 408 MB | max \|Δp\| 1e-6, 40/40 decisions agree |
| `coreml/eot_8s_int8.mlpackage.zip` | Core ML int8 (ANE) | 51 MB zipped | max \|Δp\| 0.010 (M-series Mac, CPU+NE), 40/40 decisions agree at 0.3574 |

Every format takes the same five fixed-shape inputs, made by `eot_preprocess.py`, which needs only numpy: slow AGC, then log-mel, then 4 frame scalars. The model is 4 Conformer layers from EmbeddingGemma 2's audio tower plus a 202k-parameter head. Architecture and code are unchanged from v1; only the weights differ.

**Speed:** about 22 ms per decision on the Apple Neural Engine (M-series MacBook, 8 s window, Core ML int8, median; measured while the machine was under heavy load, so a quiet device should be faster), plus a few ms of numpy preprocessing.

## Get the weights

The weights are on Hugging Face: **[ShahirHF/haku-machiwake](https://huggingface.co/ShahirHF/haku-machiwake)** (`model.safetensors`, `onnx/eot_model.onnx`, `coreml/eot_8s_int8.mlpackage.zip`). The Core ML zip is also attached to the [GitHub release](../../releases). `SHA256SUMS` covers every file.

```bash
pip install huggingface_hub
huggingface-cli download ShahirHF/haku-machiwake --local-dir .
```

## Quick start

```bash
pip install numpy torch safetensors soundfile
python example.py            # reads turn.wav (16 kHz mono)
```

```python
from eot_model import EOTModel
model = EOTModel.from_pretrained(".")
p = model.predict(wav)   # 16 kHz mono float32 in [-1, 1] (int16 / 32767); last 8 s used; call 200 ms into a pause
```

ONNX / Core ML: `x = eot_preprocess.preprocess(wav, mel["mel_window"], mel["mel_filters"])` with `mel = np.load("mel.npz")`. Then run the model on `{name: x[name] for name in INPUT_NAMES}` and read `prob`.

## How to use it in a voice agent: pick a policy, not just a threshold

Score once, 200 ms into each pause. Respond when the silence has lasted at least `action_delay` **and** p ≥ `threshold`. If the score stays low, respond at `timeout` anyway. Policies tuned on our held-out dialogue dev set (phone calls + meetings, never eot-bench; also in `config.json`):

| Policy | threshold | action delay | timeout | false cut-offs (dev) | mean response delay (dev) |
|---|---:|---:|---:|---:|---:|
| fast | 0.52 | 0.2 s | 1.5 s | 19.8% | 0.68 s |
| balanced | 0.53 | 0.7 s | 2.0 s | 9.9% | 1.19 s |
| safe | 0.66 | 1.0 s | 2.5 s | 4.9% | 1.88 s |

`config.json` → `threshold` (0.3574) is the F1 cut for single clips on the dev set. These are starting points: **tune on your own traffic**, since score distributions shift with microphones, codecs and domains.

## Limits (measured)

- **English:** p99lab turn-1-mini, an English-only 5.4 MB model, is still slightly better on plain English: 22.6% vs 23.5% false cut-offs at 300 ms on the eot-bench general cohort.
- **Short replies** ("Yes, sir.", "Okay. It's…") remain hard: 49% at 300 ms (v1 52%), poor for every small model.
- **Meetings:** far-field multi-speaker audio is still weak. AMI test AUC 0.63 (close-talk) / 0.54 (distant mic), vs v1 0.53/0.51 and Smart Turn 0.65/0.61.
- **Noise floor in the pause:** adding −90 dBFS dither changes P(end) by 0.026 on average and up to 0.19 (40 clips × 3 seeds; v1 0.020 / 0.24). Feed it the raw capture, without extra dither or comfort noise.
- **Single speaker:** it does not know what the agent said and does not model other speakers.
- **Sign-offs:** "thanks, goodbye"-type phrases followed by more speech score high, and "anything else I can help you with?" can score low.

## Training

- **Base:** v1 (EmbeddingGemma 2 audio tower layers 0–3, Apache-2.0, + head). Layers 2–3 and the head are fine-tuned; the rest are frozen.
- **Data (all CC BY 4.0):** [smart-turn-data-v3.2-train](https://huggingface.co/datasets/pipecat-ai/smart-turn-data-v3.2-train) (23 languages, part TTS); HarperValleyBank (synthetic-scenario phone calls, 41 h); ICSI meetings (197 h); AMI train split (6 h). End/hold labels come from word timings. Augmentation: noise, reverberation, telephone band-pass, G.711 μ-law, low noise floors and comfort noise.
- **Selection and calibration:** held-out HarperValleyBank calls, ICSI meetings and smart-turn human clips.
- **No private or customer audio** was used. eot-bench and AMI test/validation were used only for evaluation.

## Licence

Apache-2.0. See `LICENSE`, `NOTICE` and `LICENCES.md` (EmbeddingGemma 2 modified-work notice; CC BY 4.0 data attributions).
