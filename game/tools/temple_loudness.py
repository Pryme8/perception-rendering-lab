"""How loud every temple sound really is to an ear, so that a number in deep/hear.js means loudness and not what a file happens to contain.

  python game/tools/temple_loudness.py        writes game/audio/temple/trim.json

Loudness as in ITU-R BS.1770 (highs lifted, rumble mostly ignored). Loops: the whole file is brought to -23. Short sounds: their loudest 0.4 seconds are, and one trim
serves all variants of a sound. trim.json holds the factor for each.
"""
import json, re, subprocess
from pathlib import Path
import numpy as np
A = Path(__file__).resolve().parent.parent / "audio"; SR = 48000; SHARED = "fall-a fall-b cascade hum bed drip pop creak pebbles splash rustle".split()
def k_power(f):
    x = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-af", "biquad=b0=1.53512485958697:b1=-2.69169618940638:b2=1.19839281085285:a0=1:a1=-1.69065929318241:a2=0.73248077421585,biquad=b0=1:b1=-2:b2=1:a0=1:a1=-1.99004745483398:a2=0.99007225036621", "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"], capture_output=True, check=True).stdout, np.float32).astype(np.float64)
    c = np.concatenate([[0], np.cumsum(x ** 2)]); n = int(.4 * SR); return c[-1] / len(x), ((c[n:] - c[:-n]) / n).max() if len(x) > n else c[-1] / n
own = json.loads((A / "temple" / "sounds.json").read_text()); trim = {}
for name in [*own, *SHARED]:
    d = A / ("temple" if name in own else "scene"); one = d / f"{name}.ogg"; L = [k_power(one)[0]] if one.exists() else [k_power(f)[1] for f in sorted(d.glob(f"{name}-*.ogg")) if re.fullmatch(name + r"-\d+", f.stem)]
    now = -.691 + 10 * np.log10(np.mean(L)); trim[name] = round(float(10 ** ((-23 - now) / 20)), 3); print(f"{name:10} {now:6.1f}  x {trim[name]}")
(A / "temple" / "trim.json").write_text(json.dumps(trim))
