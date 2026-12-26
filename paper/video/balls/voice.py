"""Ball scene film, step 2: speaks every narration line with the local Kokoro model (same voice as the first film).

  Z:/Work/models/kokoro/venv/Scripts/python.exe paper/video/balls/voice.py

Reads balls/lines.json, writes footage/balls/voice/L001.wav ... (git-ignored). Nothing is downloaded.
"""
import json
from pathlib import Path
import numpy as np
import soundfile as sf
from kokoro_onnx import Kokoro

HERE = Path(__file__).resolve().parent
FILES = Path("Z:/Work/models/kokoro/files")
k = Kokoro(str(FILES / "kokoro-v1.0.onnx"), str(FILES / "voices-v1.0.bin"))
style = k.get_voice_style("af_heart") * 0.5 + k.get_voice_style("am_michael") * 0.5
lines = json.loads((HERE / "lines.json").read_text(encoding="utf-8"))["lines"]
out = HERE.parent / "footage" / "balls" / "voice"
total = 0.0
for i, l in enumerate(lines):
    x, sr = k.create(l["text"], voice=style, speed=0.94, lang="en-us")
    x = np.asarray(x, np.float32)
    env = np.convolve(np.abs(x), np.ones(480) / 480, "same")          # trim the silence either side
    heard = np.nonzero(env > env.max() * 0.02)[0]
    x = x[max(0, heard[0] - int(0.03 * sr)):heard[-1] + int(0.08 * sr)]
    sf.write(out / f"L{i + 1:03d}.wav", x, sr, subtype="PCM_16")
    total += len(x) / sr
print(f"{len(lines)} lines: {total:.0f} s of speech")
