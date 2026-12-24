"""A quiet backing bed for the film: slow soft chords, no drums, no melody, nothing that competes with a voice.

  python paper/video/backing.py [minutes]     writes paper/video/footage/backing2.wav (git-ignored), default 12 minutes

Four chords in D, 16 seconds each, every one fading into the next. Each note is a few slightly detuned sine partials
with the upper ones rolled off, so it stays under the range where speech is understood (1 to 4 kHz) but is still heard on small speakers
(the first version sat an octave lower and 7 dB quieter and could not be heard in the preview).
"""
import sys
from pathlib import Path
import numpy as np
import wave

SR, HOLD, FADE = 48000, 16.0, 5.0
MINUTES = float(sys.argv[1]) if len(sys.argv) > 1 else 12.0
CHORDS = [[50, 57, 62, 64, 69, 74], [47, 54, 59, 62, 66, 71], [43, 55, 59, 62, 66, 71], [45, 52, 57, 59, 64, 69]]   # Dadd9, Bm, Gmaj7, Asus2
rng = np.random.default_rng(7)

def chord(notes, seconds):
    t = np.arange(int(seconds * SR), dtype=np.float32) / SR
    out = np.zeros((len(t), 2), np.float32)
    for n in notes:
        f = 440 * 2 ** ((n - 69) / 12)
        for k, amp in ((1, 1.0), (2, 0.28), (3, 0.10)):
            for cents in (-5, 0, 6):
                ph = rng.uniform(0, 2 * np.pi)
                pan = rng.uniform(0.25, 0.75)
                slow = 1 + 0.25 * np.sin(2 * np.pi * rng.uniform(0.03, 0.09) * t + ph)      # a slow swell on each voice
                w = amp / (1 + f * k / 1200) * slow * np.sin(2 * np.pi * f * k * 2 ** (cents / 1200) * t + ph)
                out[:, 0] += (1 - pan) * w
                out[:, 1] += pan * w
    env = np.ones(len(t), np.float32)
    n = int(FADE * SR)
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n, dtype=np.float32))
    env[:n], env[-n:] = ramp, ramp[::-1]
    return out * env[:, None]

total = int(MINUTES * 60 * SR)
mix = np.zeros((total + int((HOLD + FADE) * SR), 2), np.float32)
i = 0
while i * HOLD * SR < total:
    a = int(i * HOLD * SR)
    c = chord(CHORDS[i % 4], HOLD + FADE)
    mix[a:a + len(c)] += c
    i += 1
mix = mix[:total]
edge = int(6 * SR)
mix[:edge] *= np.linspace(0, 1, edge, dtype=np.float32)[:, None] ** 2
mix[-edge:] *= np.linspace(1, 0, edge, dtype=np.float32)[:, None] ** 2
mix *= 10 ** (-7 / 20) / np.abs(mix).max()                                                   # peaks at -7 dB
out = Path(__file__).resolve().parent / "footage" / "backing2.wav"
with wave.open(str(out), "wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((mix * 32767).astype("<i2").tobytes())
rms = 20 * np.log10(np.sqrt((mix ** 2).mean()))
print(out, f"{MINUTES:g} min, peak -7.0 dB, RMS {rms:.1f} dB")
