"""The temple's machine: water wheel, gears and puzzle props, from stone_kit.  blender -b -P temple_machine_parts.py -- out_root [piece ...]
Turning parts have their axle at the origin, along y."""
import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.dont_write_bytecode = True
from stone_kit import *
A = sys.argv[sys.argv.index('--') + 1:]; ROOT = A[0]; TAU = 2 * math.pi
def polar(t): return V((math.cos(t), 0, math.sin(t))), V((-math.sin(t), 0, math.cos(t)))
def arc(rad, n, o=0): return [((rad * math.cos(t), rad * math.sin(t)), (math.cos(t), math.sin(t))) for t in [TAU * (k + o) / n for k in range(n + 1)]]
def bar(p, q, w, d, wide=V((0, 1, 0)), to='wood', bevel=.05, jitter=.02, chips=1):
    """A beam from p to q; w across, d along 'wide'."""
    p, q = V(p), V(q); t = (q - p).normalized(); s = wide.cross(t).normalized() * w / 2; u = wide.normalized() * d / 2; stone([p - s - u, p + s - u, p + s + u, p - s + u, q - s - u, q + s - u, q + s + u, q - s + u], bevel=bevel, jitter=jitter, chips=chips, to=to)
def radial(t, r0, r1, w, y0, y1, w1=None, to='bronze', bevel=.03, jitter=0, chips=0):
    a, b = polar(t); w1 = w if w1 is None else w1; Y = lambda y: V((0, y, 0)); stone([a * r0 - b * w / 2 + Y(y0), a * r0 + b * w / 2 + Y(y0), a * r0 + b * w / 2 + Y(y1), a * r0 - b * w / 2 + Y(y1), a * r1 - b * w1 / 2 + Y(y0), a * r1 + b * w1 / 2 + Y(y0), a * r1 + b * w1 / 2 + Y(y1), a * r1 - b * w1 / 2 + Y(y1)], bevel=bevel, jitter=jitter, chips=chips, to=to)
def disc(r0, r1, y0, y1, n=48, to='bronze', o=(0, 0, 0)): lathe([(r0, -y0), (r1, -y0), (r1, -y1), (r0, -y1)][::-1], n, o, to)      # y0 is the front
def sunface(y, s=1.0):
    disc(0, 1.0 * s, y - .12, y + .3, 32); disc(.86 * s, 1.0 * s, y - .22, y, 32)
    for k in range(12): radial(TAU * (k + .5) / 12, .56 * s, .84 * s, .2 * s, y - .2, y, .04 * s)
    disc(0, .56 * s, y - .24, y, 24)
    for e in (-1, 1): disc(.0, .13 * s, y - .33, y - .2, 14, o=(e * .21 * s, 0, .13 * s))
    box(-.07 * s, .07 * s, y - .42, y - .2, -.12 * s, .2 * s, .015, bevel=.03, chips=0, to='bronze'); box(-.25 * s, .25 * s, y - .33, y - .2, -.32 * s, -.22 * s, bevel=.03, chips=0, to='bronze')
def wheel():
    W = 1.15; put_ring = lambda y0, y1: ring(arc(5.05, 16), 0, .78, y0, y1, bevel=.05, chips=1, to='wood')
    for a in (0, 180):
        turn(a); put_ring(-W - .1, -W + .16); lathe([(5.8, W - .2), (5.8, W + .2), (6.02, W + .2), (6.02, W - .2)], 64, (0, 0, 0), 'bronze'); disc(.55, .98, -W - .3, -W + .3, 32)
        for k in range(8): radial(TAU * k / 8, .7, 5.75, .52, -W - .26, -W + .06, to='wood', bevel=.05, jitter=.02, chips=1); radial(TAU * k / 8, 5.0, 5.78, .74, -W - .34, -W - .1); a_, _ = polar(TAU * k / 8); disc(0, .11, -W - .42, -W - .3, 10, o=(a_.x * 5.4, 0, a_.z * 5.4))
        sunface(-W - .55, .95)
    turn(); disc(0, .5, -W - .6, W + .6, 20, 'wood')
    for k in range(32): radial(TAU * (k + .5) / 32, 4.92, 5.04, .97, -W + .02, W - .02, to='wood', bevel=.02)      # the drum
    for k in range(16):      # buckets: a floor board and a slanted front board
        t = TAU * (k + .5) / 16; a, b = polar(t); p = a * 5.02; q = a * 5.5 + b * .12; e = a * 5.97 + b * .75; bar(p, q, .09, 2 * W - .1, to='wood', bevel=.02, jitter=.01, chips=0); bar(q, e, .09, 2 * W - .1, to='wood', bevel=.02, jitter=.01, chips=0)
def wheel_stand():
    for s in (-1, 1):
        y = s * 2.05
        for x in (-1, 1): bar((x * 3.0, y, -7.4), (x * .42, y, -.75), .62, .62, bevel=.07, jitter=.05, chips=2); slab(*sorted((x * 2.3, x * 3.8)), *sorted((s * 1.45, s * 2.75)), -7.6, -6.9, 2, 1, bevel=.1)
        box(-1.05, 1.05, y - .42, y + .42, -.95, -.42, bevel=.07, jitter=.03, chips=2, to='wood'); bar((-1.9, y, -4.4), (1.9, y, -4.4), .42, .36, bevel=.05)
        for x in (-1, 1): box(*sorted((x * .5, x * .95)), y - .36, y + .36, -.42, .2, bevel=.05, chips=1, to='wood')
        disc(.0, .16, y - .5, y + .5, 12, o=(0, 0, -.68))
def gear_sun():
    """The great flat gear of the island, 8 m wide; lies down in the scene."""
    disc(0, 3.35, -.2, .3, 48, 'stone'); ring(arc(2.55, 12), 0, .8, -.34, .1, bevel=.07, chips=2); ring(arc(1.6, 8, .5), 0, .85, -.42, .1, bevel=.07, chips=1); disc(2.44, 2.56, -.44, 0, 48); disc(1.5, 1.62, -.5, 0, 40)
    for k in range(24): radial(TAU * k / 24, 3.25, 4.0, .56, -.3, .3, .4, 'stone', .06, .02, 1)
    for k in range(12): t = TAU * (k + .5) / 12; a, b = polar(t); spiral((a.x * 2.95, -.4, a.z * 2.95), tuple(-b), tuple(a), (0, -1, 0), .58, 1.5, .07)
    for k in range(8): radial(TAU * k / 8, 1.68, 2.36, .4, -.5, -.3, .06)
    sunface(-.36, 1.5)
def gear_bronze():
    disc(.62, 1.42, -.1, .1, 40); disc(1.22, 1.5, -.2, .2, 40); [radial(TAU * k / 12, 1.42, 1.9, .42, -.18, .18, .26, bevel=.04) for k in range(12)]
    for a in range(4): radial(TAU * a / 4, .42, .72, 1.44 if a % 2 else .86, -.24, .24, bevel=.04)
def gear_peg():
    ring(arc(.95, 8), 0, .55, -.2, .2, bevel=.05, chips=1, to='wood'); disc(0, .34, -.32, .32, 20); [radial(TAU * (k + .5) / 4, .25, 1.0, .3, -.14, .14, to='wood', bevel=.04) for k in range(4)]; disc(1.12, 1.24, -.24, .24, 40)
    for k in range(16): radial(TAU * k / 16, 1.3, 1.86, .19, -.1, .1, .15, 'wood', .035)
def raft():
    for i in range(7): x = -1.35 + i * .45; disc(0, .215, -1.75 + R.uniform(-.12, .12), 1.75 + R.uniform(-.12, .12), 12, 'wood', (x, 0, .24))
    for y in (-1.2, 1.2): box(-1.7, 1.7, y - .14, y + .14, .44, .62, bevel=.04, chips=1, to='wood'); [box(x - .07, x + .07, y - .18, y + .18, .4, .7, bevel=.03, chips=0, to='bronze') for x in (-1.45, 0, 1.45)]
    course(.7, .62, .86, 2, bevel=.05, jitter=.015)
def mirror():
    slab(-1.0, 1.0, -.55, .55, 0, .3, 2, 1, bevel=.07); slab(-.8, .8, -.42, .42, .3, .56, 1, 1, bevel=.06)
    ring([((1.32 * math.cos(t), 1.95 + 1.32 * math.sin(t)), (math.cos(t), math.sin(t))) for t in [math.pi * (1 + .1 + .8 * k / 6) for k in range(7)]], 0, .34, -.24, .24, bevel=.06, chips=1)
    for s in (-1, 1): box(*sorted((s * 1.22, s * 1.62)), -.3, .3, 1.5, 2.15, bevel=.07, chips=1); spiral((s * 1.42, -.3, 1.83), (1, 0, 0), (0, 0, 1), (0, -1, 0), .34, 1.5, .05, flip=s); disc(0, .1, -.2, .2, 10, o=(s * 1.2, 0, 1.95))
def mirror_disc():
    disc(0, 1.0, -.05, .05, 48); disc(.98, 1.18, -.12, .12, 48); disc(1.02, 1.08, -.17, 0, 48); [radial(TAU * k / 24, 1.09, 1.17, .1, -.15, 0, bevel=.02) for k in range(24)]
def valve():
    course(.75, 0, .3, 2, bevel=.07); course(.55, .3, .55, 1, bevel=.06); turn(0, (0, 0, 0), -90); lathe([(0, .5), (.3, .5), (.34, .62), (.2, .7), (.16, 1.0), (.0, 1.0)], 20, (0, 0, 0), 'bronze')
def valve_wheel():
    disc(.55, .68, -.06, .06, 36); disc(0, .15, -.1, .1, 16); [radial(TAU * k / 4, .1, .6, .1, -.045, .045, bevel=.02) for k in range(4)]; [disc(0, .07, -.3, .1, 10, o=(.61 * math.cos(TAU * (k + .5) / 4), 0, .61 * math.sin(TAU * (k + .5) / 4))) for k in range(4)]
def gate_frame():
    for s in (-1, 1):
        for a, b in cuts(0, 3.0, 3): box(*sorted((s * .75, s * 1.25)), -.45, .45, a + .01, b - .01, bevel=.08, chips=2)
    box(-1.45, 1.45, -.52, .52, 3.0, 3.6, bevel=.11, chips=4); [spiral((x, -.52, 3.3), (1, 0, 0), (0, 0, 1), (0, -1, 0), .46, 1.5, .06, flip=f) for x, f in ((-.9, -1), (0, 1), (.9, 1))]; slab(-1.3, 1.3, -.5, .5, -.3, 0, 2, 1, bevel=.07)
def gate():
    box(-.8, .8, -.09, .09, 0, 1.7, bevel=.03, jitter=0, chips=0, to='bronze'); [box(-.78, .78, -.15, 0, z, z + .14, bevel=.03, jitter=0, chips=0, to='bronze') for z in (.08, .78, 1.48)]; [box(x - .07, x + .07, -.14, 0, .1, 1.6, bevel=.03, jitter=0, chips=0, to='bronze') for x in (-.66, 0, .66)]; [disc(0, .05, -.2, -.1, 8, o=(x, 0, z)) for x in (-.66, 0, .66) for z in (.15, .85, 1.55)]; box(-.09, .09, -.09, .09, 1.7, 3.2, bevel=.03, chips=0, to='bronze')
def peg():
    """What a gear sits on: a bronze pin in a round stone, standing out of the wall."""
    disc(.0, .17, -.42, 1.1, 16); disc(.0, .22, -.02, .1, 16); disc(0, .46, .62, 1.12, 20, 'stone'); disc(.3, .42, .56, .66, 24)
def shaft():
    """One metre of beam along y; the layout stretches it."""
    lathe([(0, -.5), (.24, -.5), (.24, .5), (0, .5)], 8, (0, 0, 0), 'wood')
def chute():
    """Boards that carry the water from the end of the aqueduct over to the middle of the wheel, and past its top, so it falls into the buckets on the side that goes down. x = 0 is the end of the channel."""
    A = lambda u, s, h: V((u * 1.2, -.60 * u * u * (3 - 2 * u) + s * (.535 - .06 * u), -.02 - .16 * u + h)); n = 4      # u along, s across -1..1, h above the floor
    def plank(u0, u1, s0, s1, h0, h1, o=0): stone([A(u0, s0, h0) + V((0, o, 0)), A(u0, s1, h0) + V((0, o, 0)), A(u0, s1, h1) + V((0, o, 0)), A(u0, s0, h1) + V((0, o, 0)), A(u1, s0, h0) + V((0, o, 0)), A(u1, s1, h0) + V((0, o, 0)), A(u1, s1, h1) + V((0, o, 0)), A(u1, s0, h1) + V((0, o, 0))], bevel=.018, jitter=.006, chips=0, to='wood')
    for k in range(n):
        u0, u1 = k / n - .004, (k + 1) / n + .004
        for j in range(3): plank(u0, u1, -1.12 + .747 * j + .01, -1.12 + .747 * (j + 1) - .01, -.10, 0)
        for s in (-1, 1):
            for h in (0, .23): plank(u0, u1, *sorted((s * 1.0, s * 1.16)), h + .004, h + .224)
    for u in (.10, .52, .93):
        for s in (-1, 1): plank(u - .045, u + .045, *sorted((s * 1.15, s * 1.30)), -.18, .50)
        plank(u - .05, u + .05, -1.30, 1.30, -.20, -.10)
def low_arch():
    """A wall 8 m wide with a way through for a raft, half under water: the stones step together until only the middle is high. z = 0 is the walkway, the sill lies at -1.15 and its feet stand on the pool floor.
    deep/raft.js needs its opening: 4.2 m wide, and in the middle clear up to 2.5 m."""
    h = skip(1.15, 6.85, -9, 4.05)
    for a in (0, 180):
        turn(a)
        for s in (-1, 1): q = lambda u, v: sorted((s * u, s * v)); slab(*q(2.75, 4), -.85, 0, 0, .7, 1, 1, bevel=.12, chips=3); slab(*q(2.75, 4), -.68, 0, .7, 1.05, 1, 1); wall((s * 3.4 - .6, -.55), (s * 3.4 + .6, -.55), -4.1, -.02, 3, .55, (0, -1), wide=1.3, push=.08)
        wall((-4, -.5), (4, -.5), 1.05, 6.5, 5, .5, (0, -1), wide=1.5, push=.09, hole=h)
        for i in range(8): spiral((-3.5 + i, -.6, 7.0), (1, 0, 0), (0, 0, 1), (0, -1, 0), .8, 1.5, .08, flip=1 if i % 2 else -1)
        slab(-4, 4, -.62, 0, 6.52, 7.5, 5, 1, bevel=.07, chips=2); slab(-4, 4, -.82, 0, 7.52, 8, 4, 1, bevel=.12, chips=3)
    turn()
    for s in (-1, 1):
        for i, (a, b) in enumerate(cuts(-4.2, 1.4, 4)): box(*sorted((s * 2.1, s * (2.86 + .1 * (i % 2)))), -1.02, 1.02, a + .01, b - .01, bevel=.11, jitter=.02, chips=3)
        box(*sorted((s * 1.72, s * 2.96)), -1.06, 1.06, 1.41, 1.95, bevel=.09, jitter=.02, chips=2); box(*sorted((s * 1.3, s * 3.0)), -1.1, 1.1, 1.97, 2.5, bevel=.09, jitter=.02, chips=2)
    slab(-2.1, 2.1, -1.0, 1.0, -1.6, -1.15, 3, 1, bevel=.06, jitter=.01, chips=1); slab(-2.1, 2.1, -.8, .8, -4.2, -1.61, 2, 1, bevel=.1)
    box(-3.0, 3.0, -1.15, 1.15, 2.52, 3.4, bevel=.13, jitter=.0, chips=0); slab(-2.92, 2.92, -.95, .95, 3.42, 4.04, 3, 1, bevel=.12)
    for a in (0, 180): turn(a); [spiral((x, -1.13, 2.97), (1, 0, 0), (0, 0, 1), (0, -1, 0), .7, 1.5, .08, flip=f) for x, f in ((-2.4, -1), (-1.45, -1), (-.5, -1), (.5, 1), (1.45, 1), (2.4, 1))]
    turn(); [core(*sorted((s * 2.5, s * 4)), -.35, .35, -4.1, 7.8, 0) for s in (-1, 1)]; core(-2.5, 2.5, -.35, .35, 3.9, 7.8, 0)
    for s in (-1, 1): box(*sorted((s * 2.25, s * 3.95)), -.4, .4, -4.1, 2.45, bevel=.02, jitter=0, chips=0, to='core')
    box(-3.2, 3.2, -.4, .4, 2.75, 4.6, bevel=.02, jitter=0, chips=0, to='core'); box(-2.05, 2.05, -.5, .5, -4.1, -1.3, bevel=.02, jitter=0, chips=0, to='core')
def mooring():
    """A stone a boat lies at: a carved post with a bronze ring."""
    course(.36, 0, .2, 1, bevel=.05); box(-.27, .27, -.27, .27, .2, .66, taper=.02, bevel=.05, jitter=.01, chips=1); [spiral((0, -.27, .43), (1, 0, 0), (0, 0, 1), (0, -1, 0), .34, 1.5, .05) for _ in (0,)]; course(.33, .67, .84, 1, bevel=.06)
    disc(0, .07, .2, .36, 10, o=(0, 0, .5)); disc(.12, .18, .33, .39, 20, o=(0, 0, .38))
PIECES = {'chute': chute, 'wheel': wheel, 'wheel-stand': wheel_stand, 'gear-sun': gear_sun, 'gear-bronze': gear_bronze, 'gear-peg': gear_peg, 'raft': raft, 'mirror-stand': mirror, 'mirror': mirror_disc, 'valve': valve, 'valve-wheel': valve_wheel, 'gate-frame': gate_frame, 'gate': gate, 'peg': peg, 'shaft': shaft, 'low-arch': low_arch, 'mooring': mooring}
for i, (n, f) in enumerate(PIECES.items()):
    if len(A) < 2 or n in A[1:]: begin(200 + (i - 1) % 90); f(); turn(); finish(f'{ROOT}/{n}', floor=n in ('mirror-stand', 'valve', 'mooring'))
