"""Cuts one recorded run of the deep temple down to the moments that solve something.   python condense.py FOLDER out.mp4 [plan]
FOLDER holds run.json (the time of every picture, and the autopilot's log), film.h264 and sound.pcm (44.1 kHz stereo, in step with the game's clock)."""
import sys, json, subprocess as sp, numpy as np
from PIL import Image, ImageDraw, ImageFont
D, OUT = sys.argv[1] + '/', sys.argv[2]; R = json.load(open(D + 'run.json', encoding='utf8')); LOG = R['log']; W, H = R['size']; FPS = 30; X = .23      # X: length of a cross-fade
E = lambda text, n=1, after=0: [l[0] for l in LOG if l[1] == 'E' and l[2].startswith(text) and l[0] >= after][n - 1]
V = lambda name: next(l[0] for l in LOG if l[1] == 'event' and l[2] == name)
S = lambda text: next(l[0] for l in LOG if l[1] == 'step' and l[2].startswith(text))
G, U, F, T = V('gears'), V('float'), V('raft'), V('god'); pin, up, down, valve = 'Put the gear on this pin', 'Pick up the gear', 'Put the gear down', 'Turn the valve'; dip, load, mir = 'Dip the pot', 'Set the full pot', 'Take hold of the mirror'
# from, to (seconds of the game), how much faster, words at the start
CUT = [(.6, 6.6, 2.2, ''), (7.6, 10.8, 1, ''),
 (E(valve) - .8, E(valve) + 4.6, 1.35, '1   Wake the water wheel'), (E(valve, 2) - .4, E(valve, 2) + 4.2, 1.35, ''), (V('push') + .5, V('push') + 6.8, 1.35, ''), (V('wheel') + .1, V('wheel') + 8, 1.4, ''),
 (E(up) - .9, E(up) + .8, 1.1, '2   Find the cog that fits'), (E(pin) - .4, E(pin) + 2.8, 1.1, ''), (E(up, 2) - .5, E(up, 2) + .7, 1.1, ''), (E(pin, 2) - .4, E(pin, 2) + 2.7, 1.1, ''), (E(up, 3) - .5, E(up, 3) + .8, 1.1, ''), (E(pin, 3) - .6, E(pin, 3) + 3.4, 1.1, ''), (V('roof') + .2, V('roof') + 9, 1.4, ''), (S('The sunbeam strikes') + .3, S('The sunbeam strikes') + 4.0, 1.2, ''),
 (E('Take hold of the raft') - .7, E('Take hold of the raft') + 2.4, 1.1, '3   Get the raft under the arch'), (E('Take the gear off', 2) - .5, E('Take the gear off', 2) + 1.0, 1.1, ''), (E(valve, 3) - .3, E(valve, 3) + 1.9, 1.1, ''), (U + .7, U + 9, 1.6, ''), (S('The mirror strikes') - 3.4, S('The mirror strikes') + 1.5, 1.5, ''),
 (E(dip) - 3.6, E(load) + .5, 1.6, ''), (E(dip, 2) - .4, E(load, 2) + .4, 1.4, ''), (E(dip, 3) - .4, E(load, 3) + .6, 1.4, ''), (S('Under the arch') - 8.5, S('Under the arch') + 1.5, 2.4, ''), (F + .4, F + 7.4, 1.5, ''),
 (E(mir) - .4, S('So the light has to go') - .3, 1.4, '4   Bring the light to his eyes'), (S('This mirror turns') - 4.5, S('This mirror turns') + 2.4, 1.7, ''), (E('Lift the pot off the raft') - .3, E('Set the full pot on the raft', 5) + .3, 1.7, ''), (S('Now it bows') + .3, S('Now it bows') + 3.4, 1.4, ''), (T - 2.3, T, 1.1, ''), (T + .1, T + 17, 1.6, ''),
 (S('The light from the eyes') + .3, S('The light from the eyes') + 4.2, 1.5, '5   Trade the idol for light'), (E('Take the jade idol') - .5, V('dark') + 6, 1.4, ''), (E('Set the pot on the pan') - .4, E('Set the pot on the pan') + 2.3, 1.2, ''), (E('Set the pot on the pan', 2) - .4, E('Set the pot on the pan', 2) + 1.7, 1.2, ''), (E('Hold: pour') - .4, V('idol') - .1, 2.4, ''), (V('idol'), V('idol') + 11.5, 1.6, ''), (E('Take the jade idol', 2) - .7, E('Take the jade idol', 2) + 1.6, 1.1, ''), (V('stair') + .3, V('stair') + 20, 2, ''),
 (E('Set the idol on the raft') - .5, E('Set the idol on the raft') + 1.0, 1.1, '6   Ride the flood out'), (V('flood') - 2.9, V('flood'), 1.2, ''), (V('flood') + .1, V('flood') + 12, 1.6, ''), (E('Take hold of the raft', 1, V('flood')) + .5, E('Let go of the raft', 1, V('flood')) - .5, 6, ''), (V('top') + .1, V('top') + 6.6, 1.5, ''), (E('Take the jade idol', 3) - .5, E('Take the jade idol', 3) + 1, 1.1, ''), (V('out') - 9, V('out'), 3, ''), (V('out') + .1, V('out') + 7.4, 1.25, '')]
at = 0.; P = []
for a, b, s, w in CUT:
    d = round((b - a) / s * FPS); assert b > a and d > 12, (a, b, w); P.append([a, s, d, w, round(at * FPS)]); at += d / FPS - X
TOTAL = P[-1][4] + P[-1][2]; print(f'{len(P)} pieces, {TOTAL / FPS:.1f} s')
if len(sys.argv) > 3: [print(f'{p[4] / FPS:6.1f}  from {p[0]:6.1f}, {p[2] / FPS:4.1f} s, x{p[1]}  {p[3]}') for p in P]; sys.exit()
# ---- pictures: which recorded picture belongs to which moment
tm = np.array([q[0] / 60 for q in R['at']]); need = {}
nx = round(X * FPS); jobs = [[] for _ in range(TOTAL)]
for k, (a, s, d, w, o) in enumerate(P):
    for i in range(d): j = int(np.searchsorted(tm, a + i * s / FPS - 1e-6)); j = min(j, len(tm) - 1); jobs[o + i].append((j, 1.0 if k == 0 or i >= nx else (i + 1) / (nx + 1)))
font = lambda z: ImageFont.truetype('C:/Windows/Fonts/pala.ttf', z)
def words(t, big=False):
    im = Image.new('L', (W, H)); sh = Image.new('L', (W, H)); z = 92 if big else 50; f = font(z * H // 1080); x, y = ((W - ImageDraw.Draw(im).textlength(t, f)) / 2, H * .44) if big else (W * .05, H * .865)
    ImageDraw.Draw(im).text((x, y), t, 255, f); ImageDraw.Draw(sh).text((x + 2, y + 3), t, 190, f); return np.asarray(im, 'f4') / 255, np.asarray(sh, 'f4') / 255
TX = [(p[4], 3.2, *words(p[3])) for p in P if p[3]] + [(15, 3.0, *words('The deep temple', True))]
dec = sp.Popen(['ffmpeg', '-v', 'error', '-r', '30', '-i', D + 'film.h264', '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-'], stdout=sp.PIPE, bufsize=10**8)
enc = sp.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-s', f'{W}x{H}', '-r', '30', '-i', '-', '-c:v', 'libx264', '-crf', '15', '-preset', 'veryfast', '-pix_fmt', 'yuv420p', D + 'cut.mp4'], stdin=sp.PIPE)
n = W * H * 3 // 2; have = {}; seen = -1
def picture(j):
    global seen
    while seen < j:
        b = dec.stdout.read(n); assert len(b) == n, f'the film ends at picture {seen}'; seen += 1
        if seen in wanted: have[seen] = np.frombuffer(b, 'u1')
    return have[j]
wanted = {j for q in jobs for j, _ in q}
for o, q in enumerate(jobs):
    y = picture(q[0][0])
    for j, u in q[1:]: z = picture(j); y = (y.astype('f4') * (1 - u) + z.astype('f4') * u + .5).astype('u1')
    g = min(1, (o + 1) / 20, (TOTAL - o) / 36); y = y.copy() if g >= 1 else None or np.concatenate([16 + (y[:W * H].astype('f4') - 16) * g, 128 + (y[W * H:].astype('f4') - 128) * g]).astype('u1')
    for t, long, ink, shade in TX:
        u = (o - t) / FPS; f = min(1, max(0, u / .4), max(0, (long - u) / .5))
        if f <= 0: continue
        Y = y[:W * H].reshape(H, W).astype('f4'); Y = Y + (16 - Y) * shade * f; Y = Y + (226 - Y) * ink * f; m = (np.maximum(ink, shade)[::2, ::2] * f).ravel(); C = y[W * H:].astype('f4'); h = W * H // 4; C[:h] += (120 - C[:h]) * m; C[h:] += (134 - C[h:]) * m; y = np.concatenate([Y.ravel(), C]).astype('u1')
    enc.stdin.write(y.tobytes())
    for j in [j for j in have if j < q[0][0] - 2]: del have[j]
enc.stdin.close(); enc.wait(); dec.kill()
# ---- sound: the same pieces, as fast as their pictures but not higher in pitch
fl = []; inp = []
for k, (a, s, d, w, o) in enumerate(P):
    inp += ['-f', 's16le', '-ar', '44100', '-ac', '2', '-ss', f'{a:.3f}', '-t', f'{d / FPS * s + .3:.3f}', '-i', D + 'sound.pcm']; L = d / FPS; v = 1 if s < 2 else .6
    fl.append(f'[{k}:a]atempo={s},atrim=0:{L:.3f},volume={v},afade=t=in:d={X}:curve=qsin,afade=t=out:st={L - X:.3f}:d={X}:curve=qsin,adelay={round(o / FPS * 1000)}:all=1[s{k}]')
sp.run(['ffmpeg', '-v', 'error', '-y', *inp, '-filter_complex', ';'.join(fl) + ';' + ''.join(f'[s{k}]' for k in range(len(P))) + f'amix=inputs={len(P)}:normalize=0:duration=longest,atrim=0:{TOTAL / FPS:.3f},afade=t=out:st={TOTAL / FPS - 1.4:.2f}:d=1.4,loudnorm=I=-18:TP=-1.5:LRA=14[a]', '-map', '[a]', '-ar', '48000', D + 'cut.wav'], check=True)
sp.run(['ffmpeg', '-v', 'error', '-y', '-i', D + 'cut.mp4', '-i', D + 'cut.wav', '-c:v', 'libx264', '-crf', '19', '-preset', 'medium', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k', '-movflags', '+faststart', '-shortest', OUT], check=True); print('saved', OUT)
