"""Minimal usage. pip install numpy torch safetensors soundfile"""
import numpy as np, soundfile as sf
from eot_model import EOTModel

model = EOTModel.from_pretrained(".")            # this folder
wav, sr = sf.read("turn.wav", dtype="float32")    # 16 kHz mono, ending ~200 ms into a pause
assert sr == 16000
p = model.predict(wav)                            # P(user has finished their turn); uses the last 8 s
pol = model.config["streaming_policies"]["balanced"]
print(f"P(end of turn) = {p:.3f}  ->  respond: {p >= pol['threshold']} (after {pol['action_delay_s']} s of silence)")
