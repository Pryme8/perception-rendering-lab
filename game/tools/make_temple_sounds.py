"""Cuts the deep temple's sounds from the downloaded recordings, and makes the few that no free recording was found for (clay, bronze tone, steam).

  python game/tools/make_temple_sounds.py        writes game/audio/temple/*.ogg and sounds.json

The falls, fires, drips, creaks and splashes of the jungle scene (audio/scene, tools/make_sounds.py) are used again by the temple and are not made here.
Loops have their end faded into their start. Places to cut were found by measuring. No tags are kept. Credits: audio/CREDITS.md.
"""
import json, subprocess
from pathlib import Path
import numpy as np
SR = 48000; ROOT = Path(__file__).resolve().parent.parent / "audio"; SRC, OUT = ROOT / "source", ROOT / "temple"; OUT.mkdir(exist_ok=True)
R = np.random.default_rng(7); W, A, J = "temple/wikimedia/", "temple/archive-org/", "archive-org/"

def load(f, a=0, n=None, ch=1, filt=None, rate=1.0):          # rate below 1: slower and deeper, like a bigger thing
    af = [q for q in [filt, f"asetrate={int(SR * rate)},aresample={SR}" if rate != 1 else None] if q]
    c = ["ffmpeg", "-v", "error", "-ss", str(a)] + (["-t", str(n)] if n else []) + ["-i", str(SRC / f), "-af", ",".join([f"aresample={SR}"] + af), "-ac", str(ch), "-ar", str(SR), "-f", "f32le", "-"]
    x = np.frombuffer(subprocess.run(c, capture_output=True, check=True).stdout, np.float32).reshape(-1, ch).copy(); assert len(x) > 200, f; return x
db = lambda v: 20 * np.log10(v + 1e-9)
def loudest(x, w=.05):
    e, n = (x ** 2).mean(1).astype(np.float64), int(w * SR); s = np.concatenate([[0], np.cumsum(e)]); p = (s[n:] - s[:-n]) / n if len(x) > n else [e.mean()]; return db(np.sqrt(np.max(p)))
def level(x, want, peak=-1.5, whole=False):
    x = x * 10 ** ((want - (db(np.sqrt((x ** 2).mean())) if whole else loudest(x))) / 20); top = 10 ** (peak / 20); a = np.abs(x); k = top * .6; return np.where(a > k, np.sign(x) * (k + (top - k) * np.tanh((a - k) / (top - k))), x)
def ends(x, i=.004, o=.12):
    a, b = int(i * SR), min(int(o * SR), len(x) // 2); x = x.copy(); x[:a] *= np.linspace(0, 1, a)[:, None]; x[-b:] *= np.linspace(1, 0, b)[:, None] ** 2; return x
def seam(x, f=2.0): n = int(f * SR); t = np.linspace(0, np.pi / 2, n)[:, None]; y = x[:-n].copy(); y[:n] = x[:n] * np.sin(t) + x[-n:] * np.cos(t); return y
def even(x, w=1.5):                                            # takes slow swells out of a loop, so the scene alone decides how loud it is
    n = int(w * SR); c = np.cumsum(np.pad((x ** 2).mean(1).astype(np.float64), (n // 2 + 1, n - n // 2), "reflect")); e = (c[n:] - c[:-n])[:len(x)] / n; return x * np.clip(np.sqrt(np.median(e) / (e + 1e-12)), .3, 2.5)[:, None]
def ogg(name, x, rate): subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", str(x.shape[1]), "-i", "-", "-map_metadata", "-1", "-c:a", "libopus", "-b:a", f"{rate}k", str(OUT / f"{name}.ogg")], input=x.astype(np.float32).tobytes(), check=True)
def add(*L):
    y = np.zeros((max(int(t * SR) + len(x) for t, x in L), 1), np.float32)
    for t, x in L: i = int(t * SR); y[i:i + len(x)] += x
    return y
info = {}
def loop(name, x, want=-22, f=2.0, flat=True, kb=56): x = level(seam(even(x) if flat else x, f), want, whole=True); ogg(name, x, kb); info[name] = {"loop": 1, "s": round(len(x) / SR, 2)}
def shots(name, L, want=-14, o=.12, kb=56):
    for k, x in enumerate(L): ogg(f"{name}-{k}", level(ends(x, o=min(o, len(x) / SR / 2)), want), kb)
    info[name] = {"n": len(L)}
tone = lambda T, parts: sum(a * np.exp(-np.arange(int(T * SR)) / SR / d) * np.sin(2 * np.pi * f * np.arange(int(T * SR)) / SR + p) for f, a, d, p in parts)[:, None].astype(np.float32)
def noise(T, lo, hi, env):                                     # noise between two pitches with a loudness curve
    n = int(T * SR); S = np.fft.rfft(R.standard_normal(n)); q = np.fft.rfftfreq(n, 1 / SR); S *= 1 / (1 + (lo / np.maximum(q, 1)) ** 4) / (1 + (q / hi) ** 4); x = np.fft.irfft(S, n); return (x / x.std() * env(np.arange(n) / SR))[:, None].astype(np.float32)

# stone moving on stone
loop("roll", load(W + "olive-mill.ogg", 19, 21, filt="highpass=f=45,equalizer=f=240:t=q:w=.8:g=-7,lowpass=f=6000,treble=g=6:f=2200"), -20)              # an olive mill's stone: the great discs and doors
loop("grind", load(W + "quern.ogg", 6, 26, filt="highpass=f=70"), -20, 1.2, False)                       # a hand quern: gates and small things
loop("gears", load(W + "wood-gear.ogg", 14, 26, filt="highpass=f=90,equalizer=f=1500:t=q:w=.7:g=6"), -21, 1.6)
loop("axle", load(W + "crank-wheel.ogg", 3.2, 18, filt="highpass=f=70,equalizer=f=260:t=q:w=.8:g=-7,treble=g=4:f=2000"), -21, 1.6)
loop("onwheel", load(W + "waterwheel.ogg", 42, 22, filt="highpass=f=80"), -21)
loop("bronze", load(W + "rub-metal-door.wav", .1, 4.3, filt="highpass=f=500"), -24, .8)
loop("lap", load(A + "lapping.mp3", 62, 30, 2, "highpass=f=110"), -25, 2.5, False, 88)
loop("breath", load(A + "cave-atmos.mp3", 14, 70, 2, "highpass=f=130,lowpass=f=900"), -27, 5, True, 72)  # air moving in a cave
for n, a in (("blaze", 62), ("blaze-b", 196)): loop(n, load(J + "loop-fire.mp3", a, 26, filt="highpass=f=380,highpass=f=300,treble=g=5:f=2500"), -24, 2.5, False)   # the same fire as in the jungle, without the wind that rumbled in the microphone
loop("torrent", load(J + "loop-big-waterfall.wav", 12, 26, filt="highpass=f=110,equalizer=f=270:t=q:w=.7:g=-7,treble=g=5:f=2600"), -20, 2.5)
loop("pour", load(J + "loop-thin-fall-a.mp3", 84, 10, filt="highpass=f=700,lowpass=f=7000"), -21, 1.5)
u = load(J + "loop-big-waterfall.wav", 60, 13, 2, "lowpass=f=420", .5); v = load(A + "lapping-pier.mp3", 20, 13, 2, "highpass=f=60,lowpass=f=700", .5); n = min(len(u), len(v)); loop("under", level(u[:n], -26, whole=True) + level(v[:n], -24, whole=True), -24, 3, True, 72)

tap = [2.78, 6.70, 7.18, 8.01, 11.22, 11.99, 12.24, 12.51]; G = W + "grind-tap-rocks.ogg"; at = lambda f, t, n, filt=None, rate=1.0: load(f, max(t - .025 * 1, 0), n, 1, filt, rate)
# a sandal on stone: a soft knock of the heel, then the sole rubs over it
def step(k):
    t = tap[k]; sole = noise(.13, 700, 3800, lambda s: np.minimum(s / .03, 1) * np.exp(-np.maximum(s - .03, 0) / .030)); heel = level(ends(at(G, t, .11, "highpass=f=260,lowpass=f=2400", .82), o=.05), -21); toe = level(ends(at(G, tap[(k + 3) % 8], .08, "highpass=f=350,lowpass=f=3500", .95), o=.05), -24)
    return add((0, heel), (.035 + .012 * R.random(), level(sole, -23 + 2 * R.random())), (.09 + .02 * R.random(), toe))
shots("step", [step(k) for k in range(8)], -18, .05); B = A + "steps-bridge.mp3"
shots("stepwood", [at(B, t, .28, "highpass=f=70,lowpass=f=5000", .92) for t in (.57, 1.49, 3.37, 5.80, 6.59, 8.33, 10.76, 11.52)], -18, .1)
S = A + "swim.wav"; shots("stroke", [at(S, t, n, "highpass=f=130") for t, n in ((37.0, 1.1), (38.6, .9), (39.05, 1.2), (41.0, 1.0), (42.5, .9), (44.0, 1.3))], -20, .4)
shots("wade", [at(S, t, .5, "highpass=f=260", 1.12) for t in (37.12, 38.78, 39.15, 41.12, 42.6, 44.1)], -20, .3); shots("plunge", [at(S, 4.98, 2.8, "highpass=f=70"), at(S, 69.1, 3.0, "highpass=f=70")], -13, 1.2)
thump = lambda f, T: tone(T, [(f, 1, T / 5, 0), (f * 1.62, .5, T / 8, 1), (f * 2.4, .25, T / 12, 2)])
shots("thud", [add((0, level(at(G, t, .22, None, .42), -14)), (0, level(ends(thump(f, .7), .003), -15)), (.02, level(at(G, t2, .3, "highpass=f=200", .7), -26))) for t, t2, f in ((8.01, 11.99, 58), (12.24, 7.18, 51), (6.70, 12.51, 64))], -11, .3)  # a great stone comes to rest
C = A + "rocks-cliff.mp3"; shots("rubble", [load(C, a, n, 1, "highpass=f=60", .72) for a, n in ((32.0, 2.4), (75.4, 2.8), (123.2, 2.0), (6.6, 2.6))], -13, .8)
M = W + "metal-pole-hits.wav"; shots("clank", [add((0, level(at(M, t, .5, "highpass=f=180,lowpass=f=6000", .55), -14)), (0, level(ends(tone(1.2, [(r * f, a, d, 0) for r, a, d in ((1, 1, .5), (1.51, .6, .35), (2.31, .5, .25), (3.27, .3, .16), (4.4, .2, .09))]), .002), -20))) for t, f in ((2.80, 211), (3.99, 196), (6.18, 224), (12.17, 203))], -14, .4)    # bronze on bronze
Q = W + "scratch-metal-door.wav"; shots("squeak", [load(Q, a, n, 1, "highpass=f=700", .8) for a, n in ((.42, 1.0), (1.2, .9), (3.95, .5))], -23, .25)
# burnt clay: every pot, and every shard, rings at its own few pitches and is silent again at once
def clay(f, T=.35, d=.05): return tone(T, [(f * r * (1 + .02 * R.standard_normal()), a, d * q, R.random() * 6) for r, a, q in ((1, 1, 1), (1.74, .7, .7), (2.41, .6, .5), (3.38, .45, .35), (4.63, .3, .25), (6.1, .2, .18))])
def broken():
    L = [(0, level(at(G, tap[R.integers(8)], .1, "highpass=f=250", .8), -13)), (0, level(clay(430 + 90 * R.random(), .3, .035), -13)), (0, level(noise(.12, 900, 9000, lambda s: np.exp(-s / .018)), -17))]
    for i in range(26): t = .01 + R.exponential(.16); L.append((min(t, 1.2), level(ends(clay(900 + 2300 * R.random() ** 1.5, .14, .012 + .014 * R.random()), .001, .05), -19 - 13 * t - 6 * R.random())))
    return add(*L, (.05, level(load("wikimedia/shot-pebbles.wav", 4.0, .9, 1, "highpass=f=900", 1.3), -27)))
shots("shatter", [broken() for _ in range(4)], -12, .3); shots("clay", [add((0, clay(380 + 70 * k, .3, .045)), (0, level(noise(.05, 300, 3000, lambda s: np.exp(-s / .006)), -20))) for k in range(4)], -18, .15)
shots("hiss", [noise(4.5, 1600, 9500, lambda s: np.minimum(s / .02, 1) * (.75 * np.exp(-s / .35) + .3 * np.exp(-s / 1.5)) * (1 + .35 * np.sin(23 * s + 3 * np.sin(5 * s)))) for _ in range(2)], -16, 1)
# when something wakes: a bronze bowl, struck softly. Two that nearly agree, so it wavers
bowl = lambda f: add((0, ends(tone(7, [(f * r * e, a, d, 0) for r, a, d in ((1, 1, 2.6), (2.71, .5, 1.6), (5.15, .22, .8), (8.2, .08, .35)) for e in (1, 1.0035)]), .012, 1.5)))
shots("bowl", [bowl(f) for f in (110, 146.8, 164.8)], -16, 1.5)
# a foot on a mushroom: the wet flesh gives, water is pressed out in small bubbles, and it lets go again with a suck
def bubble(f, T=.035, up=1.9): t = np.arange(int(T * SR)) / SR; return (np.sin(2 * np.pi * np.cumsum(f * (1 + (up - 1) * t / T)) / SR) * np.sin(np.pi * t / T) ** 2)[:, None].astype(np.float32)
def squish(k):
    lo = 1 + .12 * R.standard_normal(); press = noise(.17, 220 * lo, 1150 * lo, lambda s: np.minimum(s / .018, 1) * np.exp(-np.maximum(s - .03, 0) / .045) * (1 + .5 * np.sin(2 * np.pi * (34 + 9 * k % 17) * s))); suck = noise(.12, 500, 2300 * lo, lambda s: (s / .12) ** 2 * np.minimum((.12 - s) / .012, 1))
    return add((0, level(ends(tone(.16, [(92 * lo, 1, .035, 0), (151 * lo, .5, .022, 1)]), .004, .05), -22)), (.006, level(press, -19)), (.19 + .03 * R.random(), level(suck, -27)), *[(.02 + .20 * R.random(), level(bubble(R.uniform(260, 780)), -26 - 5 * R.random())) for _ in range(5)])
shots("squish", [squish(k) for k in range(6)], -18, .06)
(OUT / "sounds.json").write_text(json.dumps(info, indent=1)); F = list(OUT.glob("*.ogg")); print(json.dumps(info)); print(round(sum(p.stat().st_size for p in F) / 1e6, 2), "MB in", len(F), "files")
