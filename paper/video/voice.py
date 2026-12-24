"""Speaks every narration line to a WAV with the local Kokoro speech model (Apache-2.0, already on this machine).

  Z:/Work/models/kokoro/venv/Scripts/python.exe paper/video/voice.py [voice] [speed]

  Default voice "blend": an even mix of af_heart and am_michael at speed 0.94, the voice the earlier film used
  (FLMaestro scripts/speak.py). Or name one voice (`list` prints them).

Reads voice/narration.lines.json, writes footage/voice/L001.wav ... (git-ignored). Nothing is downloaded.
"""
import json, sys
from pathlib import Path
import numpy as np
import soundfile as sf
from kokoro_onnx import Kokoro

HERE = Path(__file__).resolve().parent
FILES = Path("Z:/Work/models/kokoro/files")
voice = sys.argv[1] if len(sys.argv) > 1 else "blend"
speed = float(sys.argv[2]) if len(sys.argv) > 2 else 0.94
k = Kokoro(str(FILES / "kokoro-v1.0.onnx"), str(FILES / "voices-v1.0.bin"))
if voice == "list":
    sys.exit(" ".join(sorted(k.get_voices())))
style = k.get_voice_style("af_heart") * 0.5 + k.get_voice_style("am_michael") * 0.5 if voice == "blend" else voice
lines = json.loads((HERE / "voice" / "narration.lines.json").read_text(encoding="utf-8"))["lines"]
out = HERE / "footage" / "voice"
out.mkdir(parents=True, exist_ok=True)
total = 0.0
for i, l in enumerate(lines):
    x, sr = k.create(l["text"], voice=style, speed=speed, lang="en-us")
    x = np.asarray(x, np.float32)
    env = np.convolve(np.abs(x), np.ones(480) / 480, "same")          # trim the silence either side
    heard = np.nonzero(env > env.max() * 0.02)[0]
    x = x[max(0, heard[0] - int(0.03 * sr)):heard[-1] + int(0.08 * sr)]
    sf.write(out / f"L{i + 1:03d}.wav", x, sr, subtype="PCM_16")
    total += len(x) / sr
print(f"{len(lines)} lines by {voice} at speed {speed}: {total:.0f} s of speech")
