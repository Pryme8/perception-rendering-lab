"""Cuts the scene's sounds from the downloaded recordings and mixes the ambient bed and the temple hum in MusicMachine (M2).

  m2 serve --port 8791 --no-audio            (from Z:/Work/gitHub/FLMaestro/m2/target/release)
  python game/tools/make_sounds.py           writes game/audio/scene/*.ogg and game/audio/scene/sounds.json

Loops are cut with their end faded into their start, so they repeat without a seam. Calls and knocks are cut around the loudest
moments found by measuring, not by ear. No tags are kept: some recordings carry their author's email address.
"""
import json, subprocess, urllib.request
from pathlib import Path
import numpy as np
SR, API = 48000, "http://127.0.0.1:8791"
ROOT = Path(__file__).resolve().parent.parent / "audio"; SRC, OUT, TMP = ROOT / "source", ROOT / "scene", ROOT / "source" / "m2"
OUT.mkdir(exist_ok=True); TMP.mkdir(exist_ok=True)

def load(f, a=0, n=None, ch=1, filt=None):
    c = ["ffmpeg", "-v", "error", "-ss", str(a), "-i", str(SRC / f)] + (["-t", str(n)] if n else []) + (["-af", filt] if filt else []) + ["-ac", str(ch), "-ar", str(SR), "-f", "f32le", "-"]
    return np.frombuffer(subprocess.run(c, capture_output=True).stdout, np.float32).reshape(-1, ch).copy()
db = lambda v: 20 * np.log10(v + 1e-9)
def loudest(x, w=.4):                                  # level of the loudest w seconds
    e, n = (x ** 2).mean(1).astype(np.float64), int(w * SR); s = np.concatenate([[0], np.cumsum(e)]); p = (s[n:] - s[:-n]) / n if len(x) > n else [e.mean()]
    return db(np.sqrt(np.max(p)))
def level(x, want, peak=-1.5):                         # to a wanted level, with rare peaks rounded off
    x = x * 10 ** ((want - (loudest(x) if len(x) < 8 * SR else db(np.sqrt((x ** 2).mean())))) / 20); top = 10 ** (peak / 20)
    a = np.abs(x); knee = top * .6; return np.where(a > knee, np.sign(x) * (knee + (top - knee) * np.tanh((a - knee) / (top - knee))), x)
def ends(x, i=.03, o=.15):
    a, b = int(i * SR), int(o * SR); x[:a] *= np.linspace(0, 1, a)[:, None] ** 2; x[-b:] *= np.linspace(1, 0, b)[:, None] ** 2; return x
def seam(x, f=2.5):                                    # equal-power fade of the tail into the head
    n = int(f * SR); t = np.linspace(0, np.pi / 2, n)[:, None]; y = x[:-n].copy(); y[:n] = x[:n] * np.sin(t) + x[-n:] * np.cos(t); return y
def wav(p, x): subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", str(x.shape[1]), "-i", "-", "-c:a", "pcm_f32le", str(p)], input=x.astype(np.float32).tobytes(), check=True)
def ogg(name, x, rate): subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", str(x.shape[1]), "-i", "-", "-map_metadata", "-1", "-c:a", "libopus", "-b:a", f"{rate}k", str(OUT / f"{name}.ogg")], input=x.astype(np.float32).tobytes(), check=True)
def call(path, body): return json.loads(urllib.request.urlopen(urllib.request.Request(API + path, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=110).read() or b"null")

info, A, W = {}, "archive-org/", "wikimedia/"
def loop(name, f, a, n, want=-20, filt="highpass=f=90", ch=1, rate=64): x = level(seam(load(f, a, n + 2.5, ch, filt)), want); ogg(name, x, rate); info[name] = {"loop": 1, "s": round(len(x) / SR, 2), "db": round(float(db(np.sqrt((x ** 2).mean()))), 1)}
def shots(name, f, spans, want=-16, filt="highpass=f=150", i=.03, o=.25):
    for k, (a, n) in enumerate(spans): x = level(ends(load(f, a, n, 1, filt), i, o), want); ogg(f"{name}-{k}", x, 56)
    info[name] = {"n": len(spans)}

loop("fall-big", A + "loop-big-waterfall.wav", 12, 22); loop("fall-a", A + "loop-thin-fall-a.mp3", 62, 18); loop("fall-b", A + "loop-thin-fall-b.mp3", 22, 18)
loop("cascade", A + "loop-cascade.mp3", 60, 20, filt="highpass=f=250"); loop("reeds", A + "loop-reeds.mp3", 8, 26, -24, "highpass=f=140")
loop("fire", A + "loop-fire.mp3", 62, 26, -24, "highpass=f=170,treble=g=9:f=2500"); loop("fire-b", A + "loop-fire.mp3", 196, 24, -24, "highpass=f=170,treble=g=9:f=2500")
loop("canoe", A + "loop-canoe-pontoon.mp3", 640, 36, -26, "highpass=f=150", 2, 96)
shots("piha", A + "shot-piha.mp3", [(464.3, 4.4), (479.7, 2.9), (125.5, 2.7), (117.6, 2.8)], filt="highpass=f=700", o=.5)
shots("oropendola", A + "shot-oropendola.mp3", [(62.2, 2.3), (91.6, 1.9), (40.1, 2.1), (5.1, 2.3)], filt="highpass=f=250", o=.5)
shots("frog", A + "shot-frog.mp3", [(54.3, .9), (16.1, 1.6), (10.5, 1.8), (60.1, 1.1)], filt="highpass=f=250", o=.3)
shots("owl", A + "shot-screech-owl.mp3", [(35.8, 3.2), (133.2, 3.0), (117.4, 2.6)], filt="highpass=f=300", i=.3, o=.7)
shots("howler", A + "shot-howler-monkeys.mp3", [(73, 7), (93.5, 7), (4.5, 7)], -20, "highpass=f=160,lowpass=f=1900", 1.2, 2)
shots("drip", A + "shot-cave-drips.wav", [(58.42, .8), (66.32, .8), (42.72, .8), (3.32, .8), (81.55, 1.0)], filt="highpass=f=400", i=.01)
shots("creak", A + "shot-wood-creak.mp3", [(24, 1.8), (325, 2), (229.8, 2), (277.5, 2.6)], -18)
shots("pop", A + "loop-fire.mp3", [(358.56, .4), (354.62, .4), (75.78, .4), (100.56, .4), (281.16, .4), (43.76, .4)], -20, "highpass=f=700", .005, .2)
shots("splash", W + "shot-splash.mp3", [(.05, 2.6)], o=.8); shots("pebbles", W + "shot-pebbles.wav", [(1.8, 1.9), (4.0, 1.5), (5.9, 1.1)], -18)
shots("bee", W + "shot-bumblebee.ogg", [(1, 9.6)], -20, "highpass=f=120", .8, 1.2); shots("rustle", W + "shot-leaf-rustle.wav", [(1.8, 2.8), (5, 2.4), (8.2, 3), (14, 2.6)], -22, i=.3, o=.6)
shots("crunch", W + "shot-leaf-crunch.wav", [(0, 1.9)], -22)

# --- the bed, in M2: insects, wind in the canopy, frogs far off, and a dark drone under the temple
BED, FADE = 96, 6; L = BED + FADE + 2
frogs = load(A + "bed-amazon-frogs.mp3", 50, L, 2, "highpass=f=250,lowpass=f=4200"); parts = {
  "Insects": (level(load(A + "bed-night-jungle-peten.mp3", 118, L, 2, "highpass=f=60"), -26), 0, []),
  "Wind": (level(load(A + "loop-canopy-wind.mp3", 12, L, 2, "highpass=f=50,lowpass=f=2600"), -28), -3, []),
  "Frogs": (level(frogs, -28, -14), -7, [{"kind": "reverb", "params": {"size": .85, "damping": .6, "predelay": .04, "width": 1.0, "low_cut": 250.0, "mix": .55}}])}
def m2(tracks, end, out, tail=0.0):
    while (n := len(json.loads(urllib.request.urlopen(API + "/api/project").read())["tracks"])): call("/api/track/remove", {"track": n - 1})
    call("/api/tempo", {"bpm": 60})
    for t in tracks: call("/api/track", {"track": t})
    r = call("/api/render", {"path": str(out), "start": 0, "end": end, "tail": tail}); print(out.name, {k: r.get(k) for k in ("lufs", "peak_db", "clipped_samples", "sample_rate", "warnings")})
T = []
for name, (x, vol, fx) in parts.items():
    p = TMP / f"{name.lower()}.wav"; wav(p, x)
    T.append({"name": name, "volume_db": vol, "effects": fx, "instrument": {"kind": "sampler", "path": str(p), "params": {"gain": 0.0, "one_shot": 0.0, "pitched": 0.0, "root": 60.0}}, "patterns": {"a": {"length": L, "notes": [[0.0, L, 60, 127]]}}, "clips": [{"pattern": "a", "start": 0.0}]})
m2(T, BED + FADE + 1, TMP / "bed.wav"); x = load("m2/bed.wav", .5, BED + FADE, 2); x = level(seam(x, FADE), -26); ogg("bed", x, 112); info["bed"] = {"loop": 1, "s": round(len(x) / SR, 2)}
hum = lambda notes, vol, pan: {"name": "Hum", "volume_db": vol, "pan": pan, "instrument": {"kind": "synth", "params": {}}, "effects": [{"kind": "filter", "params": {"cutoff": 420.0}}, {"kind": "reverb", "params": {"size": .95, "damping": .5, "predelay": .03, "width": 1.0, "low_cut": 60.0, "mix": .7}}], "patterns": {"a": {"length": 40, "notes": notes}}, "clips": [{"pattern": "a", "start": 0.0}]}
m2([hum([[0, 40, 33, 90], [0, 40, 45, 60]], -6, 0), hum([[2, 14, 40, 70], [18, 14, 41, 66], [30, 10, 40, 70]], -12, .2), hum([[7, 12, 52, 44], [22, 13, 48, 40]], -16, -.3)], 40, TMP / "hum.wav")
x = level(seam(load("m2/hum.wav", 4, 34, 1), 6), -24); ogg("hum", x, 64); info["hum"] = {"loop": 1, "s": round(len(x) / SR, 2)}
(OUT / "sounds.json").write_text(json.dumps(info, indent=1)); print(json.dumps(info)); print(round(sum(p.stat().st_size for p in OUT.glob("*.ogg")) / 1e6, 2), "MB in", len(list(OUT.glob("*.ogg"))), "files")
