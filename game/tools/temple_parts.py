"""The temple's blocky pieces on a 4 m grid, built from stone_kit.  blender -b -P temple_parts.py -- out_root [piece ...]"""
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.dont_write_bytecode = True
import stone_kit as K
from stone_kit import *
A = sys.argv[sys.argv.index('--') + 1:]; ROOT = A[0]
def foot():
    course(1.6, 0, .55, 2, bevel=.12, chips=3); course(1.38, .55, .88, 2); course(1.2, .88, 1.16, 1, chips=3); course(1.04, 1.16, 1.45, 1); core(-1, 1, -1, 1, 0, 1.4)
def head(h):
    course(.93, h - 2.05, h - 1.8, 1); course(1.12, h - 1.8, h - 1.4, 1, bevel=.14, chips=3); course(.95, h - 1.4, h - 1.15, 1); course(1.1, h - 1.15, h - .9, 1); course(1.26, h - .9, h - .66, 1, chips=3); course(1.55, h - .66, h, 2, bevel=.14, chips=3); core(-.9, .9, -.9, .9, h - 1.4, h - .05)
def shaft(z0, z1, w=.84, rows=3):
    for a, b in cuts(z0, z1, rows): box(-w, w, -w, w, a + .012, b - .012, bevel=.12, jitter=.06, chips=5)
def column(h=8): foot(); band(.98, 1.45, 2.35); shaft(2.35, h - 3.0); band(.98, h - 3.0, h - 2.05); head(h)
def column_broken():
    foot(); band(.98, 1.45, 2.35); shaft(2.35, 4.4, rows=1)
    for x0, x1, y0, y1, t in ((-.84, .1, -.84, .06, 5.7), (.12, .84, -.84, -.1, 5.05), (-.84, -.02, .08, .84, 6.6), (.0, .84, -.08, .84, 5.9)): z = R.uniform(-.25, .25); stone([(x0, y0, 4.41), (x1, y0, 4.41), (x1, y1, 4.41), (x0, y1, 4.41), (x0 + .03, y0 + .03, t + z), (x1 - .1, y0 + .06, t - z), (x1 - .06, y1 - .06, t - .35), (x0 + .03, y1 - .03, t + .1)], bevel=.1, jitter=.05, chips=4)
    for x, y, a, s in ((1.75, -1.7, 20, .55), (-1.9, -1.3, 50, .4), (1.2, -2.2, 70, .25)): turn(a, (x, y, 0)); box(-s, s, -s * .8, s * .8, 0, s * 1.3, bevel=.1, jitter=.1, chips=5)
def mask(z, h):
    """A blocky carved face on the front, z .. z + h."""
    u = h / 2.0; Z = lambda a: z + a * u; f = -1.0
    box(-1.0, 1.0, f + .1, .2, Z(1.62), Z(2.0), bevel=.08, chips=1); [box(x - .13, x + .13, f - .02, f + .3, Z(1.68), Z(1.94), bevel=.05, chips=0) for x in (-.66, -.33, 0, .33, .66)]
    for s in (-1, 1):
        q = lambda a, b: sorted((s * a, s * b))
        stone([(s * .08, f - .12, Z(1.3)), (s * .95, f - .02, Z(1.42)), (s * .95, f + .4, Z(1.42)), (s * .08, f + .4, Z(1.3)), (s * .08, f - .12, Z(1.52)), (s * .95, f - .02, Z(1.62)), (s * .95, f + .4, Z(1.62)), (s * .08, f + .4, Z(1.52))], bevel=.06, chips=0)
        box(*q(.32, .78), f + .13, f + .4, Z(1.04), Z(1.3), bevel=.09, chips=0); box(*q(.24, .92), f + .02, f + .4, Z(.78), Z(1.02), bevel=.07, chips=0); box(*q(.6, .98), f + .06, f + .5, Z(.12), Z(.78), bevel=.1, chips=1); box(*q(.86, 1.0), f + .1, f + .5, Z(1.02), Z(1.32), bevel=.05, chips=0)
        box(*q(.98, 1.26), -.5, .3, Z(1.1), Z(1.75), bevel=.09, chips=1); box(*q(.98, 1.2), -.4, .3, Z(.5), Z(1.05), bevel=.09, chips=1)
    stone([(-.25, f - .3, Z(.72)), (.25, f - .3, Z(.72)), (.28, f + .3, Z(.7)), (-.28, f + .3, Z(.7)), (-.12, f - .1, Z(1.4)), (.12, f - .1, Z(1.4)), (.14, f + .3, Z(1.4)), (-.14, f + .3, Z(1.4))], bevel=.08, chips=0)
    box(-.6, .6, f - .1, f + .4, Z(.52), Z(.7), bevel=.07, chips=0); box(-.55, .55, f - .08, f + .4, Z(.1), Z(.27), bevel=.07, chips=0); [box(x - .1, x + .1, f + .1, f + .4, Z(.28), Z(.52), bevel=.03, chips=0) for x in (-.42, -.14, .14, .42)]; box(-.85, .85, f + .08, .2, Z(0), Z(.1), bevel=.04, chips=0)
def column_mask():
    foot(); band(.95, 1.45, 1.85, 4)
    for i in range(2):
        for a in (0, 180): turn(a); mask(1.88 + i * 2.05, 2.0)
        turn(); box(-.88, .88, -.88, .88, 1.88 + i * 2.05, 3.9 + i * 2.05, bevel=.08, chips=1)
    head(8)
def frieze(x0, x1, y, z0, z1, n):
    for i, (a, b) in enumerate([(x0 + (x1 - x0) * i / n, x0 + (x1 - x0) * (i + 1) / n) for i in range(n)]): box(a + .015, b - .015, y, y + .8, z0, z1, bevel=.08, jitter=.015, chips=1); spiral(((a + b) / 2, y, (z0 + z1) / 2), (1, 0, 0), (0, 0, 1), (0, -1, 0), min(b - a, z1 - z0) * .82, 1.5, .08, flip=1 if i % 2 else -1)
def bay(hole=None, top=True, z1=6.5, x=2.0):
    slab(-x, x, -.85, .5, 0, .7, 2 if x < 3 else 4, 1, bevel=.12, chips=3); slab(-x, x, -.68, .5, .7, 1.05, 3 if x < 3 else 5, 1, bevel=.09); wall((-x, -.5), (x, -.5), 1.05, z1, 5, .8, (0, -1), wide=1.5, push=.09, hole=hole)
    if top: frieze(-x, x, -.6, 6.52, 7.5, 4 if x < 3 else 8); slab(-x, x, -.82, .5, 7.52, 8, 2 if x < 3 else 4, 1, bevel=.12, chips=3)
def wall_plain(): bay(); core(-2, 2, -.3, .5, .2, 7.9, 0)
def wall_niche():
    bay(skip(.75, 3.25, 1.6, 4.9)); [core(a, b, -.3, .9, c, d, 0) for a, b, c, d in ((-2, -1.45, 1.5, 5.2), (1.45, 2, 1.5, 5.2), (-2, 2, .2, 1.5), (-2, 2, 5.2, 7.9))]; core(-2, 2, .9, 1.1, .2, 7.9, 0)
    slab(-1.45, 1.45, -.78, .8, 1.35, 1.75, 2, 1, bevel=.1); box(-1.6, 1.6, -.82, .8, 4.62, 5.25, bevel=.13, chips=4); spiral((0, -.82, 4.93), (1, 0, 0), (0, 0, 1), (0, -1, 0), .5, 1.5, .07); wall((-1.3, .75), (1.3, .75), 1.75, 4.65, 3, .4, (0, -1), wide=1.2, push=.04)
    for s in (-1, 1):
        for a, b in cuts(1.75, 4.6, 3): box(*sorted((s * 1.0, s * 1.5)), -.7, .8, a + .01, b - .01, bevel=.09, chips=2)
def wall_broken():
    lim = lambda u: 6.4 - 3.6 * max(0, min(1, (u - .6) / 2.6)); bay(lambda u0, u1, z0, z1: [(u0, u1)] if z1 <= lim((u0 + u1) / 2) + .3 else [], False); core(-2, 0, -.3, .5, .2, 4.0, 0); core(0, 2, -.3, .5, .2, 2.3, 0); core(-2, -1.0, -.3, .5, 4.0, 5.4, 0)
    for x, y, a, s in ((.9, -1.7, 15, .55), (1.75, -1.35, 60, .38), (-.4, -1.6, 40, .3), (.1, -2.3, 75, .22), (1.6, -2.2, 33, .3)): turn(a, (x, y, 0)); box(-s, s, -s * .7, s * .7, 0, s * 1.1, bevel=.1, jitter=.08, chips=5)
def pier():
    course(1.25, 0, .7, 2, bevel=.12, chips=3); course(1.08, .7, 1.05, 1); band(.95, 1.05, 1.95)
    for a, b in cuts(1.95, 6.5, 4): slab(-.82, .82, -.82, .82, a + .01, b - .01, 2 if R.random() < .6 else 1, 1, bevel=.1, chips=3)
    band(.95, 6.52, 7.5); course(1.22, 7.52, 8, 2, bevel=.12, chips=3); core(-.8, .8, -.8, .8, .2, 7.9)
def doorway():
    """A wall 8 m wide with a heavy doorway, 2.6 m wide and 3.8 m high, the same on both sides."""
    h = skip(2.05, 5.95, -1, 5.0)
    for a in (0, 180):
        turn(a)
        for s in (-1, 1): q = lambda u, v: sorted((s * u, s * v)); slab(*q(1.95, 4), -.85, 0, 0, .7, 1, 1, bevel=.12, chips=3); slab(*q(1.95, 4), -.68, 0, .7, 1.05, 2, 1)
        wall((-4, -.5), (4, -.5), 1.05, 6.5, 5, .5, (0, -1), wide=1.5, push=.09, hole=h); frieze(-4, 4, -.6, 6.52, 7.5, 8); slab(-4, 4, -.82, 0, 7.52, 8, 4, 1, bevel=.12, chips=3)
    turn()
    for s in (-1, 1):
        for i, (a, b) in enumerate(cuts(.0, 3.8, 3)): box(*sorted((s * 1.3, s * (2.15 + .12 * (i % 2)))), -1.0, 1.0, a + .01, b - .01, bevel=.13, jitter=.05, chips=3)
    box(-2.6, 2.6, -1.15, 1.15, 3.82, 4.75, bevel=.15, jitter=.04, chips=5); slab(-2.1, 2.1, -.95, .95, 4.77, 5.3, 2, 1, bevel=.12)
    for a in (0, 180): turn(a); [spiral((x, -1.13, 4.28), (1, 0, 0), (0, 0, 1), (0, -1, 0), .72, 1.5, .08, flip=f) for x, f in ((-1.9, -1), (-.95, -1), (0, 1), (.95, 1), (1.9, 1))]
    turn(); [core(*sorted((s * 1.7, s * 4)), -.35, .35, .1, 7.8, 0) for s in (-1, 1)]; core(-1.7, 1.7, -.35, .35, 4.75, 7.8, 0)
def stairs():
    n = 14; r = 4 / n; t = 6 / n
    for i in range(n): slab(-1.62, 1.62, -6 + i * t, -6 + (i + 2.4) * t if i < n - 2 else 0, i * r - (.25 if i else 0), (i + 1) * r, R.choice((2, 3)), 1, bevel=.045, jitter=.015, chips=1)
    for s in (-1, 1):
        q = lambda a, b: sorted((s * a, s * b))
        for i in range(4): y0, y1 = -6 + i * 1.5, -6 + (i + 1) * 1.5; z = (i + 1) * 1.0; box(*q(1.6, 2.0), y0 + .015, y1 - .015, 0 if i < 2 else z - 1.8, z + .28, bevel=.09, jitter=.03, chips=3); (box(*q(1.6, 1.98), y0 + .015, y1 - .015, 0, z - 1.82, bevel=.09, jitter=.03, chips=2) if i >= 2 else None)
        box(*q(1.5, 2.1), -6.7, -5.9, 0, 1.5, bevel=.12, chips=3); spiral((s * 1.8, -6.7, .78), (1, 0, 0), (0, 0, 1), (0, -1, 0), .5, 1.5, .07, flip=s); box(*q(1.42, 2.18), -6.78, -5.82, 1.5, 1.78, bevel=.09, chips=2)
def railing():
    slab(-2, 2, -.4, .4, 0, .25, 3, 1, bevel=.06); box(-2, -1.42, -.36, .36, .25, 1.3, bevel=.09, chips=2); box(-2.05, -1.37, -.42, .42, 1.3, 1.52, bevel=.07, chips=1)
    for i in range(3): a = -1.4 + i * 1.133; box(a + .01, a + 1.12, -.22, .22, .25, .98, bevel=.06, chips=1); [spiral((a + .566, y, .615), (1, 0, 0), (0, 0, 1), (0, y / abs(y), 0), .6, 1.5, .06, flip=1) for y in (-.235, .235)]
    slab(-1.4, 2, -.32, .32, .98, 1.2, 2, 1, bevel=.06)
def causeway():
    """4 m of path; its top is at 0, water level about 0.6 m below."""
    for a, b in cuts(-2, 2, 3): slab(-1.7, 1.7, a, b, -.45, 0, R.choice((2, 3)), 1, bevel=.06, jitter=.015, chips=1)
    for s in (-1, 1): [box(*sorted((s * 1.62, s * 2)), a + .01, b - .01, -.6, .16, bevel=.08, jitter=.02, chips=2) for a, b in cuts(-2, 2, 3)]; slab(-1.7, 1.7, *sorted((s * .75, s * 1.6)), -.8, -.45, 2, 1, bevel=.08); [slab(-1.35, 1.35, *sorted((s * .7, s * 1.55)), a, b, 2 if i % 2 else 1, 1, bevel=.1, chips=3) for i, (a, b) in enumerate(cuts(-3.6, -.8, 3))]
def trough():
    """4 m of aqueduct along x; the water floor is at 0."""
    slab(-2, 2, -.62, .62, -.35, 0, 3, 1, bevel=.04, jitter=.01, chips=0); slab(-2, 2, -1.05, 1.05, -.75, -.33, 2, 1, bevel=.1, chips=2)
    for s in (-1, 1):
        for a, b in cuts(-2, 2, 3): box(a + .01, b - .01, *sorted((s * .55, s * .98)), -.33, .82, bevel=.08, jitter=.02, chips=2)
        slab(-2, 2, *sorted((s * .5, s * 1.08)), .82, 1.05, 2, 1, bevel=.07)
        for x in (-1.33, 0, 1.33): spiral((x, s * .98, .26), (1, 0, 0), (0, 0, 1), (0, s, 0), .74, 1.5, .07, flip=s)
def aqueduct_pier():
    course(1.4, 0, .6, 2, bevel=.12, chips=3); course(1.2, .6, .95, 1)
    for i, (a, b) in enumerate(cuts(.95, 4.0, 3)): slab(-1.0, 1.0, -1.0, 1.0, a + .01, b - .01, 1 + i % 2, 1, bevel=.11, chips=3)
    band(1.08, 4.0, 4.85)
    for i in range(3): slab(-1.35 - i * .32, 1.35 + i * .32, -1.05, 1.05, 4.86 + i * .38, 5.22 + i * .38, 2, 1, bevel=.08)
    core(-.95, .95, -.95, .95, .2, 5.9)
def sun_door():
    """A stone ring of fourteen blocks round a bronze sun, 5.2 m across; it rolls."""
    T = 2 * math.pi; o = (0, 0, 2.6); P = lambda rad, n, h=0: [((rad * math.cos(t), rad * math.sin(t) + 2.6), (math.cos(t), math.sin(t))) for t in [T * (k + h) / n for k in range(n + 1)]]
    def ray(t, r0, r1, w0, w1, y0, y1, bend=0): u = lambda a: V((math.cos(a), 0, math.sin(a))); F = lambda r, w, y, a: V(o) + u(a) * r + V((-math.sin(a), 0, math.cos(a))) * w + V((0, y, 0)); b = t + bend; stone([F(r0, -w0, y0, t), F(r0, w0, y0, t), F(r0, w0, y1, t), F(r0, -w0, y1, t), F(r1, -w1, y0, b), F(r1, w1, y0, b), F(r1, w1, y1, b), F(r1, -w1, y1, b)], bevel=.03, jitter=0, chips=0, to='bronze')
    ring(P(1.72, 16, .5), 0, .88, -.36, .36, bevel=.13, jitter=.03, chips=3)
    for k in range(4): t = T * k / 4; ray2 = [(1.68, 2.62, -.46, .46)]; u = V((math.cos(t), 0, math.sin(t))); w = V((-math.sin(t), 0, math.cos(t))); F = lambda r, q, y: V(o) + u * r + w * q + V((0, y, 0)); stone([F(1.7, -.4, -.5), F(1.7, .4, -.5), F(1.7, .4, .5), F(1.7, -.4, .5), F(2.62, -.54, -.5), F(2.62, .54, -.5), F(2.62, .54, .5), F(2.62, -.54, .5)], bevel=.09, jitter=.01, chips=1); [spiral(tuple(V(o) + u * 2.16 + V((0, y, 0))), (1, 0, 0), (0, 0, 1), (0, y / abs(y), 0), .68, 1.5, .08) for y in (-.5, .5)]
    for a in (0, 180):
        turn(a); lathe([(.0, .0), (.0, .14), (1.76, .14), (1.76, .0)], 48, o, 'bronze'); lathe([(1.6, .1), (1.6, .26), (1.66, .3), (1.76, .3), (1.8, .1)], 48, o, 'bronze'); lathe([(.58, .1), (.58, .3), (.64, .35), (.72, .35), (.78, .28), (.78, .1)], 36, o, 'bronze'); lathe([(.0, .1), (.0, .52), (.22, .49), (.4, .4), (.5, .26), (.52, .1)], 28, o, 'bronze')
        for k in range(16): t = T * k / 16; r = 1.5 if k % 2 == 0 else 1.32; m = (.8 + r) / 2; ray(t, .76, m, .1, .085, -.24, -.1, .1); ray(t + .1, m - .03, r, .085, .015, -.24, -.1, -.1)
    turn()
def altar():
    course(1.6, 0, .35, 3, bevel=.09); course(1.25, .35, .7, 2, bevel=.09); course(.95, .7, 1.0, 1, bevel=.09, chips=3); band(.72, 1.0, 1.55); course(.95, 1.55, 1.85, 1, bevel=.1, chips=4); core(-.8, .8, -.8, .8, .1, 1.5)
    turn(0, (0, 0, 1.8), -90); lathe([(.0, .12), (.5, .16), (.64, .34), (.76, .36), (.82, .3), (.66, .0), (.0, .0)], 20, (0, 0, 0), 'stone')
# --- what the rooms are made of; tops of floors and bottoms of ceilings are at z = 0
def flat(at=(0, 0, 0)): turn(0, at, -90)      # ring and lathe lie down: their second number points up, y0 < 0 is above
def circle(r, n, h=0): return [((r * math.cos(t), r * math.sin(t)), (math.cos(t), math.sin(t))) for t in [2 * math.pi * (k + h) / n for k in range(n + 1)]]
def floor_tile():
    for a, b in cuts(-2, 2, 3): slab(-2, 2, a, b, -.4, 0, R.choice((2, 3)), 1, bevel=.05, jitter=.015, chips=2)
def edge():
    """A 4 m wall below a walkway, its top at 0."""
    slab(-2, 2, -.72, .5, -.42, 0, 3, 1, bevel=.09, chips=3); wall((-2, -.4), (2, -.4), -4.2, -.44, 3, .8, (0, -1), wide=1.6, push=.1); core(-2, 2, -.2, .5, -4.2, -.3, 0)
def relief():
    """The 4 m band between two rows of wall: one great spiral in a frame."""
    slab(-2, 2, -.75, .5, 0, .45, 2, 1, bevel=.1, chips=3); slab(-2, 2, -.75, .5, 3.55, 4, 2, 1, bevel=.1, chips=3); box(-1.52, 1.52, -.45, .5, .47, 3.53, bevel=.08, jitter=.02, chips=2); spiral((0, -.45, 2), (1, 0, 0), (0, 0, 1), (0, -1, 0), 2.75, 2.5, .2, flip=1)
    for s in (-1, 1): [box(*sorted((s * 1.54, s * 1.99)), -.62, .5, a + .01, b - .01, bevel=.08, chips=2) for a, b in cuts(.46, 3.54, 3)]
def ledge():
    """A shelf that carries a wall standing further in; its top is at 0."""
    slab(-2, 2, -2.0, .5, -.45, 0, 2, 1, bevel=.1, chips=3); slab(-2, 2, -1.55, .5, -.8, -.46, 3, 1, bevel=.08, chips=2)
    for x in (-1.3, 0, 1.3): stone([(x - .26, -.75, -2.0), (x + .26, -.75, -2.0), (x + .26, .4, -2.0), (x - .26, .4, -2.0), (x - .3, -1.5, -.82), (x + .3, -1.5, -.82), (x + .3, .4, -.82), (x - .3, .4, -.82)], bevel=.08, chips=2); spiral((x, -1.55, -.63), (1, 0, 0), (0, 0, 1), (0, -1, 0), .28, 1.5, .04)
def coffer():
    for s in (-1, 1): slab(-2, 2, *sorted((s * 1.55, s * 2)), 0, .9, 2, 1, bevel=.08, chips=2); slab(*sorted((s * 1.55, s * 2)), -1.54, 1.54, .05, .9, 1, 2, bevel=.08, chips=2)
    for s in (-1, 1): slab(-1.54, 1.54, *sorted((s * 1.2, s * 1.54)), .32, .9, 2, 1, bevel=.06); slab(*sorted((s * 1.2, s * 1.54)), -1.19, 1.19, .35, .9, 1, 1, bevel=.06)
    box(-1.2, 1.2, -1.2, 1.2, .62, .95, bevel=.05, jitter=0, chips=0); spiral((0, 0, .62), (1, 0, 0), (0, 1, 0), (0, 0, -1), 1.9, 1.5, .1)
def roof_ring():
    """A square of ceiling, 12 m wide, round an 8.4 m hole."""
    n = 24
    for k in range(n):
        a, b = 2 * math.pi * k / n, 2 * math.pi * (k + 1) / n; q = lambda t, r: (r * math.cos(t), r * math.sin(t)); out = lambda t: 6 / max(abs(math.cos(t)), abs(math.sin(t))) - .02; z = R.uniform(0, .06); m = 4.95; g = .008
        for r0, r1, z0, z1 in ((lambda t: 4.2, lambda t: m, -.25 + z, 1.1), (lambda t: m + .02, out, z, .95)): P = [(*q(a + g, r0(a)), 0), (*q(b - g, r0(b)), 0), (*q(b - g, r1(b)), 0), (*q(a + g, r1(a)), 0)]; stone([(x, y, z0) for x, y, _ in P] + [(x, y, z1) for x, y, _ in P], bevel=.09, jitter=.02, chips=2)
def roof_disc():
    """Six plates and six gaps; two of these turning against each other open and shut the roof."""
    ring(circle(3.55, 24), 0, .5, -.16, .16, bevel=.05, jitter=.01, chips=0); T = math.pi / 6
    for a in (0, 180): turn(a); lathe([(3.85, .1), (3.85, .26), (3.92, .3), (4.0, .3), (4.08, .24), (4.08, .1)], 48, (0, 0, 0), 'bronze'); lathe([(.0, .1), (.0, .42), (.35, .38), (.6, .3), (.72, .1)], 24, (0, 0, 0), 'bronze')
    turn(); lathe([(.0, -.12), (.0, .12), (.95, .12), (.95, -.12)], 24, (0, 0, 0), 'bronze')
    for k in range(6):
        t = 2 * math.pi * k / 6; F = lambda r, a, y: (r * math.cos(t + a), y, r * math.sin(t + a)); w = T / 2 * 1.04
        for r0, r1 in ((.9, 2.2), (2.22, 3.6)): stone([F(r0, -w, -.1), F(r0, w, -.1), F(r0, w, .1), F(r0, -w, .1), F(r1, -w, -.1), F(r1, w, -.1), F(r1, w, .1), F(r1, -w, .1)], bevel=.04, jitter=.01, chips=1)
        for s in (-1, 1): stone([F(.8, s * w - .02, -.15), F(.8, s * w + .02, -.15), F(.8, s * w + .02, .15), F(.8, s * w - .02, .15), F(3.6, s * w - .012, -.15), F(3.6, s * w + .012, -.15), F(3.6, s * w + .012, .15), F(3.6, s * w - .012, .15)], bevel=.015, jitter=0, chips=0, to='bronze')
def pier_short():
    course(1.22, 0, .45, 2, bevel=.12, chips=3); band(.95, .46, 1.3); [slab(-.82, .82, -.82, .82, a + .01, b - .01, 1 + k, 1, bevel=.1, chips=3) for k, (a, b) in enumerate(cuts(1.31, 2.7, 2))]; band(.95, 2.71, 3.54); course(1.22, 3.55, 4, 2, bevel=.12, chips=3); core(-.8, .8, -.8, .8, .2, 3.9)
def vault():
    """4 m of the passage, 3.2 m wide and 4 m high inside: walls that step together, stone by stone."""
    slab(-1.7, 1.7, -2, 2, -.4, 0, 2, 3, bevel=.05, jitter=.015, chips=2)
    for s in (-1, 1):
        q = lambda a, b: sorted((s * a, s * b)); slab(*q(1.45, 2.1), -2, 2, 0, .5, 1, 2, bevel=.1, chips=3)
        for z0, z1, n in ((.51, 1.35, 3), (1.36, 2.15, 2)): slab(*q(1.6, 2.2), -2, 2, z0, z1, 1, n, bevel=.09, jitter=.04, chips=3)
        for i, (z0, z1) in enumerate(cuts(2.16, 4.0, 4)): slab(*q(1.38 - i * .3, 2.3), -2, 2, z0 + .008, z1 - .008, 1, 3 - i % 2, bevel=.08, jitter=.03, chips=3)
    slab(-.8, .8, -2, 2, 4.0, 4.45, 1, 3, bevel=.09, chips=2)
def island():
    """The round stage in the middle, 14 m across, its top at 0; the gear lies in the middle."""
    flat(); ring(circle(4.25, 18), 0, 1.3, 0, .5, bevel=.07, jitter=.02, chips=2); ring(circle(5.58, 26, .5), 0, 1.42, -.1, .55, bevel=.1, jitter=.03, chips=3); lathe([(.0, -.6), (.0, -.35), (4.3, -.35), (4.3, -.6)], 36, (0, 0, 0), 'stone')
    for i, (r, z0, z1) in enumerate(((7.25, .56, 1.0), (6.7, 1.01, 2.4), (7.1, 2.41, 4.2))): ring(circle(r - 1, 22 + 2 * (i % 2), .3 * i), 0, 1, z0, z1, bevel=.11, jitter=.04, chips=3)
    turn()
    for k in range(12): t = 2 * math.pi * (k + .5) / 12; u = (math.cos(t), math.sin(t)); spiral((6.7 * u[0], 6.7 * u[1], -1.7), (-u[1], u[0], 0), (0, 0, 1), (*u, 0), .95, 1.5, .09, flip=1 if k % 2 else -1)
def fire_bowl():
    course(.62, 0, .28, 2, bevel=.06); course(.48, .28, .5, 1, bevel=.06); band(.36, .5, .98, 1, 4, .05); course(.46, .98, 1.14, 1, bevel=.05); flat((0, 0, 1.12)); lathe([(.0, .0), (.28, .0), (.6, .16), (.84, .42), (.9, .42), (.92, .5), (.78, .5), (.52, .26), (.0, .16)], 24, (0, 0, 0), 'bronze'); turn()
def scale():
    course(1.1, 0, .3, 2, bevel=.08); course(.8, .3, .55, 1, bevel=.08); band(.42, .55, 1.1, 1, 4, .05); box(-.3, .3, -.3, .3, 1.1, 1.85, taper=.06, bevel=.06, chips=2)
    for s in (-1, 1): box(-.16, .16, *sorted((s * .14, s * .28)), 1.8, 2.4, bevel=.04, chips=0, to='bronze')
def scale_beam():
    """Turns on an axle along y; a pan at each end."""
    box(-1.55, 1.55, -.07, .07, -.07, .09, bevel=.03, jitter=0, chips=0, to='bronze'); lathe([(.0, -.3), (.0, .3), (.09, .3), (.09, -.3)], 12, (0, 0, 0), 'bronze')
    for s in (-1, 1):
        for a in range(3): t = 2 * math.pi * a / 3 + .5; x, y = s * 1.45 + .42 * math.cos(t), .42 * math.sin(t); stone([(x - .015, y - .015, -.95), (x + .015, y - .015, -.95), (x + .015, y + .015, -.95), (x - .015, y + .015, -.95), (s * 1.45 - .015, -.015, 0), (s * 1.45 + .015, -.015, 0), (s * 1.45 + .015, .015, 0), (s * 1.45 - .015, .015, 0)], bevel=.005, jitter=0, chips=0, to='bronze')
        flat((s * 1.45, 0, -1.05)); lathe([(.0, .0), (.35, .02), (.52, .12), (.55, .12), (.38, -.04), (.0, -.05)], 20, (0, 0, 0), 'bronze'); turn()
def stela():
    course(.95, 0, .35, 2, bevel=.08); box(-.8, .8, -.36, .36, .35, .75, bevel=.08, chips=2); box(-.68, .68, -.27, .27, .76, 3.0, bevel=.09, jitter=.04, chips=4); box(-.78, .78, -.33, .33, 3.01, 3.3, bevel=.07, chips=2); box(-.45, .45, -.27, .27, 3.31, 3.65, bevel=.09, chips=3)
    for y in (-.27, .27): [spiral((0, y, z), (1, 0, 0), (0, 0, 1), (0, y / abs(y), 0), 1.0, 2.5 if k == 1 else 1.5, .07, flip=(-1) ** k) for k, z in enumerate((1.3, 2.42))]
def spout():
    """Where the cistern's water leaves the wall: a framed 4 m band with a channel at 2.35 m."""
    slab(-2, 2, -.75, .5, 0, .45, 2, 1, bevel=.1, chips=3); slab(-2, 2, -.75, .5, 3.55, 4, 2, 1, bevel=.1, chips=3)
    for s in (-1, 1): q = lambda a, b: sorted((s * a, s * b)); [box(*q(1.12, 1.99), -.62, .5, a + .01, b - .01, bevel=.09, chips=2) for a, b in cuts(.46, 3.54, 3)]; box(*q(.55, 1.1), -1.5, .5, 1.98, 2.95, bevel=.08, chips=2)
    slab(-1.1, 1.1, -1.5, .5, 1.6, 1.97, 1, 2, bevel=.08); box(-1.1, 1.1, -.55, .5, .47, 1.58, bevel=.08, chips=1); spiral((0, -.55, 1.02), (1, 0, 0), (0, 0, 1), (0, -1, 0), .92, 1.5, .08); box(-1.1, 1.1, -.9, .5, 2.97, 3.53, bevel=.09, chips=3); core(-1.1, 1.1, .3, .5, 1.9, 3.1, 0)
def rubble():
    for x, y, a, s in ((0, 0, 12, .85), (1.3, .5, 50, .6), (-1.2, -.3, 70, .55), (.4, -1.3, 33, .42), (-.6, 1.1, 15, .5), (1.5, -.9, 80, .3), (-1.7, .8, 5, .27), (.1, .2, 40, .5)): turn(a, (x, y, .95 if (x, y) == (.1, .2) else 0), 9 if s > .5 else 0); box(-s, s, -s * .7, s * .7, -.1, s * 1.05, bevel=.1, jitter=.08, chips=5)
    turn()
def jar():
    flat(); lathe([(.0, .0), (.17, .0), (.3, .2), (.35, .42), (.28, .62), (.17, .72), (.21, .82), (.17, .82), (.12, .72), (.22, .6), (.28, .42), (.2, .12), (.0, .1)], 20, (0, 0, 0), 'stone'); turn()
# --- other walls and bands. All keep the outline of the first ones, so any wall fits beside or under any other
def rays(x, z, y, r0, r1, n, w, h=.12):
    for i in range(n):
        t = 2 * math.pi * i / n; c, d = math.cos(t), math.sin(t); P = lambda r, k, yy: (x + r * c - k * d, yy, z + r * d + k * c); stone([P(r0, -w, y - h), P(r0, w, y - h), P(r0, w, y + .1), P(r0, -w, y + .1), P(r1, -w * .45, y - h * .7), P(r1, w * .45, y - h * .7), P(r1, w * .45, y + .1), P(r1, -w * .45, y + .1)], bevel=.04, jitter=.01, chips=0)
def topping(kind, x, n):
    if kind == 'plain': wall((-x, -.5), (x, -.5), 6.52, 7.5, 1, .8, (0, -1), wide=1.7, push=.05)
    else:
        for i in range(n):
            a, b = -x + 2 * x * i / n, -x + 2 * x * (i + 1) / n; m = (a + b) / 2; w = (b - a) / 2
            if kind == 'worn' and i == n - 2: continue
            box(a + .015, b - .015, -.6, .2, 6.52, 7.5, bevel=.08, jitter=.015, chips=5 if kind == 'worn' else 1); KIND[0] = 'carve'
            if kind == 'studs': box(m - w * .55, m + w * .55, -.74, -.5, 6.74, 7.28, bevel=.09, jitter=.01, chips=0)
            elif kind == 'steps': [box(m - w * q, m + w * q, -.70, -.5, 6.62 + .26 * k, 6.86 + .26 * k, bevel=.04, jitter=.005, chips=0) for k, q in enumerate((.82, .54, .26))]
            KIND[0] = 'stone'
            if kind == 'worn' or (kind == 'pairs' and i % 2): spiral((m, -.6, 7.01), (1, 0, 0), (0, 0, 1), (0, -1, 0), .8, 1.5, .08, flip=1 if i % 3 else -1)
            elif kind == 'pairs': KIND[0] = 'carve'; [box(m - w * .78, m + w * .78, -.69, -.5, 6.66 + .27 * k, 6.82 + .27 * k, bevel=.04, jitter=.005, chips=0) for k in range(3)]; KIND[0] = 'stone'
def wall_kind(rows, wide, foot, top, n, x=2.0, hole=None, push=.09, cap=2):
    if foot: wall((-x, -.62), (x, -.62), 0, 1.05, 1, .9, (0, -1), wide=1.35, push=.14)
    else: slab(-x, x, -.85, .5, 0, .62, 3 if x < 3 else 5, 1, bevel=.12, chips=3); slab(-x, x, -.68, .5, .62, 1.05, 2 if x < 3 else 4, 1, bevel=.09)
    wall((-x, -.5), (x, -.5), 1.05, 6.5, rows, .8, (0, -1), wide=wide, push=push, hole=hole); topping(top, x, n); slab(-x, x, -.82, .5, 7.52, 8, cap, 1, bevel=.12, chips=4); core(-x, x, -.3, .5, .2, 7.9, 0)
def wall_big(): wall_kind(4, 1.95, 1, 'studs', 5, cap=1)
def wall_small(): wall_kind(8, 1.0, 0, 'plain', 0, cap=3, push=.07)
def wall_sun():
    wall_kind(6, 1.25, 0, 'plain', 0, hole=skip(.72, 3.28, 2.35, 5.2)); y = -.5; box(-1.24, 1.24, y, .3, 2.45, 5.1, bevel=.1, jitter=.02, chips=4); KIND[0] = 'carve'; rays(0, 3.78, y, .66, 1.12, 12, .11); KIND[0] = 'stone'
    lathe([(.0, .45), (.44, .45), (.44, .62), (.34, .72), (.0, .72)], 14, (0, 0, 3.78), 'stone'); lathe([(.50, .45), (.62, .45), (.62, .64), (.50, .64)], 16, (0, 0, 3.78), 'stone')
def wall_worn():
    gone = lambda u, z: (1.3 < u < 2.5 and 3.3 < z < 4.3) or (u > 3.1 and 4.6 < z < 5.7) or (u < .9 and 2.0 < z < 3.0); wall_kind(5, 1.3, 1, 'worn', 4, push=.2, hole=lambda a, b, c, d: [] if gone((a + b) / 2, (c + d) / 2) else [(a, b)])
def wall_wide(): wall_kind(5, 1.75, 0, 'steps', 9, x=4.0, cap=5)
def wall_wide_b(): wall_kind(7, 1.35, 1, 'pairs', 8, x=4.0, cap=3)
def rim(x=2.0, a=2, b=2, sides=True):
    slab(-x, x, -.75, .5, 0, .45, a, 1, bevel=.1, chips=3); slab(-x, x, -.75, .5, 3.55, 4, b, 1, bevel=.1, chips=3)
    if sides:
        for s in (-1, 1): [box(*sorted((s * (x - .46), s * (x - .01))), -.62, .5, c + .01, d - .01, bevel=.08, chips=2) for c, d in cuts(.46, 3.54, R.choice((2, 3, 4)))]
def relief_two():
    rim(a=3, b=1, sides=False)
    for s in (-1, 1): box(*sorted((s * .03, s * 1.97)), -.45, .5, .47, 3.53, bevel=.09, jitter=.02, chips=3); spiral((s * 1.0, -.45, 2.32), (1, 0, 0), (0, 0, 1), (0, -1, 0), 1.7, 1.5, .18, flip=s); KIND[0] = 'carve'; [box(s * 1.0 + q - .22, s * 1.0 + q + .22, -.6, -.35, .68, 1.1, bevel=.08, jitter=.01, chips=0) for q in (-.6, 0, .6)]; KIND[0] = 'stone'
def relief_steps():
    rim(a=1, b=3); box(-1.52, 1.52, -.45, .5, .47, 3.53, bevel=.08, jitter=.02, chips=2); KIND[0] = 'carve'
    for k, w in enumerate((1.36, 1.02, .68, .34)): box(-w, w, -.72 + .03 * k, -.3, .64 + .5 * k, 1.11 + .5 * k, bevel=.06, jitter=.01, chips=1)
    box(-.24, .24, -.62, -.3, 2.80, 3.28, bevel=.07, jitter=.01, chips=0); [box(*sorted((s * .62, s * 1.34)), -.58, -.3, 3.02, 3.28, bevel=.05, jitter=.01, chips=0) for s in (-1, 1)]; [box(*sorted((s * 1.08, s * 1.34)), -.58, -.3, 1.95, 2.98, bevel=.05, jitter=.01, chips=0) for s in (-1, 1)]; KIND[0] = 'stone'
def relief_plain(): rim(a=2, b=3, sides=False); wall((-2, -.45), (2, -.45), .46, 3.54, 3, .8, (0, -1), wide=1.45, push=.12); core(-2, 2, -.25, .5, .3, 3.7, 0)
def relief_worn():
    rim(a=2, b=2); box(-1.52, 1.52, -.45, .5, .47, 3.53, bevel=.12, jitter=.05, chips=9); spiral((0, -.45, 2), (0, 0, 1), (1, 0, 0), (0, -1, 0), 2.75, 2.0, .16, flip=-1)
def relief_mask():
    rim(a=3, b=2); box(-1.52, 1.52, -.45, .5, .47, 3.53, bevel=.08, jitter=.02, chips=2); KIND[0] = 'carve'; turn(0, (0, .27, 0)); mask(.62, 2.75); turn(); KIND[0] = 'stone'
def relief_wide():
    rim(4.0, 4, 5); [box(-3.52 + 2.35 * i, -3.54 + 2.35 * (i + 1), -.45, .5, .47, 3.53, bevel=.07, jitter=.015, chips=2) for i in range(3)]; KIND[0] = 'carve'; X = [-3.22 + .92 * i for i in range(8)]; w = .19
    for i, x in enumerate(X):
        box(x - w, x + w, -.66, -.3, .72, 3.28, bevel=.06, jitter=.01, chips=1)
        if i < 7: z = 3.28 - 2 * w if i % 2 == 0 else .72; box(x + w + .01, X[i + 1] - w - .01, -.66, -.3, z, z + 2 * w, bevel=.06, jitter=.01, chips=0)
        if i < 7: z = 1.55 if i % 2 == 0 else 2.05; box(x + .46 - .15, x + .46 + .15, -.6, -.3, z - .15, z + .55, bevel=.06, jitter=.01, chips=0)
    KIND[0] = 'stone'
OTHERS = {'wall-big': wall_big, 'wall-small': wall_small, 'wall-sun': wall_sun, 'wall-worn': wall_worn, 'wall-wide': wall_wide, 'wall-wide-b': wall_wide_b, 'relief-two': relief_two, 'relief-steps': relief_steps, 'relief-plain': relief_plain, 'relief-worn': relief_worn, 'relief-mask': relief_mask, 'relief-wide': relief_wide}
MORE = {'floor-tile': floor_tile, 'edge': edge, 'relief': relief, 'ledge': ledge, 'coffer': coffer, 'roof-ring': roof_ring, 'roof-disc': roof_disc, 'pier-short': pier_short, 'vault': vault, 'island': island, 'fire-bowl': fire_bowl, 'scale': scale, 'scale-beam': scale_beam, 'stela': stela, 'spout': spout, 'rubble': rubble, 'jar': jar}
PIECES = {'column': column, 'column-broken': column_broken, 'column-mask': column_mask, 'wall': wall_plain, 'wall-niche': wall_niche, 'wall-broken': wall_broken, 'pier': pier, 'doorway': doorway, 'stairs': stairs, 'railing': railing, 'causeway': causeway, 'trough': trough, 'aqueduct-pier': aqueduct_pier, 'sun-door': sun_door, 'altar': altar}
PIECES.update(MORE); PIECES.update(OTHERS); HANGS = ('causeway', 'trough', 'ledge', 'coffer', 'roof-ring', 'roof-disc', 'scale-beam'); LEANS = ('wall', 'wall-niche', 'wall-broken', 'edge', 'relief', 'ledge', 'spout', *OTHERS)
for i, (n, f) in enumerate(PIECES.items()):
    if len(A) < 2 or n in A[1:]: begin(100 + i); f(); turn(); finish(f'{ROOT}/{n}', floor=n not in HANGS, keep_back=n not in LEANS)
