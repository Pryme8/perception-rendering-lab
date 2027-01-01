"""Where every piece of the deep temple stands.  python temple_layout.py out.json
Metres; x runs from the passage to the god, y to the left (wheel side), z up. Walkways are at 0, water at -1, hall floor at -4, balcony and passage at 12, ceiling at 28.
An item: piece, x, y, z, turn (degrees about z), place, and extras: s (scale x, y, z), lie (1: axle upright), roll (about its own axle), part (name of a moving thing), state."""
import json, math, sys, random
R = random.Random(3); L = []
def put(p, x, y, z=0, a=0, at='hall', **k): L.append(dict(p=p, x=round(x, 3), y=round(y, 3), z=round(z, 3), a=a, at=at, **k))
# walls: N looks at -y, S at +y, W at +x, E at -x; the line is where the back of the wall stands
FACE = dict(N=0, S=180, W=90, E=-90)
def run(side, line, cs, z, kind='wall', at='hall', skip=(), inset=0, alt=None, every=3):
    for i, c in enumerate(cs):
        if c in skip: continue
        k = alt if alt and i % every == 1 else kind; o = {'N': (c, line - inset), 'S': (c, line + inset), 'W': (line + inset, c), 'E': (line - inset, c)}[side]; put(k, *o, z, FACE[side], at)
def tiles(xs, ys, z, kind='floor-tile', at='hall', skip=()):
    for x in xs:
        for y in ys:
            if (x, y) not in skip: put(kind, x, y, z, R.choice((0, 90, 180, 270)), at)
X = list(range(16, 70, 4)); Y = list(range(-16, 17, 4))      # middles of the bays: 14 by 9
# --- the hall, 56 by 36 by 28 m
tiles(X, Y, -4, skip=[(x, y) for x in (58, 62, 66) for y in Y if y < 9])
for side, line, cs in (('N', 18, X), ('S', -18, X), ('W', 14, Y), ('E', 70, Y)):
    hide = [c for c in cs if (side == 'E' and abs(c) <= 8)]; low = hide + ([c for c in cs if c <= 4] if side == 'W' else [])
    run(side, line, cs, 0, 'edge', skip=low + [c for c in cs if side == 'E' and c < 10] + [c for c in cs if side == 'S' and 40 < c < 48])
    run(side, line, cs, 0, 'wall', skip=low + {'N': [44, 48], 'S': [60, 64]}.get(side, []) + ([c for c in cs if c <= 36] if side == 'S' else []), alt='wall-niche', every=4)
    run(side, line, cs, 8, 'relief', skip=low + ([16] if side == 'W' else []))
    run(side, line, cs, 12, 'wall', skip=hide + ([0, -4] if side == 'W' else []), alt='wall-niche', every=5)
    run(side, line, cs, 20, 'ledge'); run(side, line, cs, 20, 'wall', inset=1.0)
run('S', -18, [c for c in X if c <= 36], 0, 'wall')      # behind the stair
put('doorway', 46, 18, 0, 0); put('doorway', 62, -18, 0, 0); put('doorway', 14, -2, 12, 90)
for x in (26, 34, 42, 50, 58, 66):
    for y, a, ok in ((17.2, 0, True), (-17.2, 180, x > 40)):
        if ok and not (y > 0 and x == 42): put('pier', x, y, 0, a); put('pier-short', x, y, 8, a); put('pier', x, y, 12, a)
        if y > 0 and x == 42: put('pier-short', x, y, 8, a); put('pier', x, y, 12, a)
for x, y, a in [(x, 17.2, 0) for x in (26, 34, 50, 58, 66)] + [(50, -17.2, 180), (69.2, 10.4, 90)]: put('pier-short', x, y, -4, a)      # a pier stands on the floor of the pool, not on the air over it
for y in (10.4, -10.4): put('pier', 69.2, y, 0, 90); put('pier-short', 69.2, y, 8, 90); put('pier', 69.2, y, 12, 90)
tiles(X, Y, 28, 'coffer', skip=[(x, y) for x in (40, 44, 48) for y in (-4, 0, 4)]); put('roof-ring', 44, 0, 28)
put('roof-disc', 44, 0, 29.6, 0, lie=1, part='roof-disc-1', state='open'); put('roof-disc', 44, 0, 30.1, 0, lie=1, part='roof-disc-2', state='open')
# --- balcony, stair, dock
tiles((16, 20), range(-16, 5, 4), 12.015, at='balcony'); BY = list(range(-16, 5, 4))
for z, k in ((4, 'wall'), (4, 'edge')): run('W', 21.6, BY, z, k, 'balcony'); 
run('W', 21.6, BY, 0, 'edge', 'balcony'); run('S', 5.6, (16, 20), 4, 'wall', 'balcony'); run('S', 5.6, (16, 20), 4, 'edge', 'balcony'); run('S', 5.6, (16, 20), 0, 'edge', 'balcony')
for y in range(-12, 5, 4): put('railing', 21.6, y, 12, 90, 'balcony', s=[1, 1, .68])
for x in (16, 20): put('railing', x, 5.6, 12, 180, 'balcony', s=[1, 1, .68])
for i in range(3): put('stairs', 22 + 6 * i, -16, 8 - 4 * i, 90, 'stair')
# the wall under the flights: each row reaches from the balcony (22) to where the next flight stands on its own feet (28, 34, 40), stone against stone; a gap let one in under the steps, an overlap showed as a slanted cut
for z, end, n in ((8, 28, 2), (4, 34, 3), (0, 40, 4)):
    put('edge', 20, -14.4, z, 180, 'stair'); w = (end - 22) / n; [put('edge', 22 + w * (i + .5), -14.4, z, 180, 'stair', s=[w / 4, 1, 1]) for i in range(n)]
tiles((42, 46), (-16, -12), 0, at='dock'); run('S', -10.5, (42, 46), 0, 'edge', 'dock'); run('W', 47.5, (-16, -12), 0, 'edge', 'dock'); run('E', 40.5, (-12,), 0, 'edge', 'dock')
# --- the island and its three paths
put('island', 44, 0, 0, 0, 'island'); put('gear-sun', 44, 0, -.32, 0, 'island', lie=1, part='great-gear'); put('mirror-stand', 44, 0, .0, 60, 'island', part='mirror-stand'); put('mirror', 44, 0, 1.95, 60, 'island', part='mirror', tilt=-49)
put('causeway', 46, -8.4, -.05, 0, 'paths'); [put('causeway', 46, y, -.05, 180, 'paths') for y in (8, 12, 16)]; put('causeway', 53.4, 0, -.05, 90, 'paths', s=[1, 1.3, 1])
# --- the aqueduct and the wheel. The wheel turns: nothing may stand inside its drum (6.05 m round, 1.6 m to each side); `node deep/test.mjs concept/temple turn` checks it
for x in X[:6]: put('trough', x, 15.0, 9.9, 0, 'aqueduct')      # deep/flow.js knows this channel: its floor is at 9.88, and it ends past the top of the wheel
for x in (18, 23.8, 29.65): put('aqueduct-pier', x, 15.0, 3.13, 0, 'aqueduct'); put('pier', x, 15.0, -4.87, 0, 'aqueduct')
[put('shrooms-wall', x, y, z, 0, 'grown', s=[s, s, s]) for x, y, z, s in ((18.6, 17.34, 12.8, 1.35), (23.4, 17.22, 12.35, 1.6), (31.1, 17.30, 12.6, 1.7), (36.6, 17.30, 12.45, 1.6))]      # out of the wall over the channel: they light the water
put('chute', 37.97, 15.0, 9.9, 0, 'aqueduct')
put('spout', 14, 16, 8, 90, 'aqueduct'); put('gate-frame', 26.6, 15.0, 10.2, 90, 'aqueduct', s=[.62, .6, .7]); put('gate', 26.6, 15.0, 9.92, 90, 'aqueduct', s=[.62, .6, .7], part='gate-main', state='shut')
put('gate-frame', 21, 13.9, 9.95, 0, 'aqueduct', s=[.5, .55, .42]); put('backing', 21, 13.86, 9.9, 0, 'aqueduct', s=[.22, 1, 1.35]); put('gate', 21, 13.74, 9.95, 0, 'aqueduct', s=[.5, .6, .36], part='gate-overflow', state='open')
for x, n in ((17.3, 'overflow'), (20.5, 'main')): put('valve', x, 4.35, 12, 0, 'balcony'); put('valve-wheel', x, 4.35, 13.06, 0, 'balcony', lie=1, part='valve-' + n)
put('wheel', 38, 14.2, 2.9, 0, 'wheel', part='wheel'); put('wheel-stand', 38, 14.2, 2.9, 0, 'wheel'); put('column-totem', 50, 13.4, -7.0, 0, 'props'); put('fire-bowl', 50, 13.4, 1.0, 0, 'wheel', fire=1)      # beside the way to the wheel works, never on it
# --- the god, his platform and the door behind him
P = list(range(-16, 9, 4)); tiles((58, 62, 66, 70, 74), P, 0, at='god', skip=[(x, y) for x in (70, 74) for y in P if y < -8]); [put('floor-tile', 69, y, 0, 0, 'god', s=[.5, 1, 1]) for y in (-12, -16)]; run('E', 56.5, P, 0, 'edge', 'god'); run('S', 9.5, (58, 62, 66, 70), 0, 'edge', 'god'); put('GOD', 69, 0, 0, -90, 'god')
for z, k in ((8, 'relief'), (12, 'wall')): run('E', 75.2, (-8, -4, 0, 4, 8), z, k, 'god'); run('N', 10, (72,), z, k, 'god'); run('S', -10, (72,), z, k, 'god')
run('N', 10, (72,), 0, 'wall', 'god'); run('S', -10, (72,), 0, 'wall', 'god'); run('E', 75.2, (-8, 8), 0, 'wall', 'god'); put('doorway', 75.6, -2 + 2, 0, 90, 'god'); tiles((72, 76), (-8, -4, 0, 4, 8), 20, 'coffer', 'god'); put('sun-door', 73.5, 0, 0, 90, 'god', part='sun-door', state='shut')
for y in (-1, 1): put('stela', 59.6, 3.5 * y, 0, -90, 'god'); put('fire-bowl', 59.8, 5.9 * y, 0, 0, 'god', fire=1)
# --- sun room, 16 by 16 by 8 m
SX, SY = (78, 82, 86, 90), (-6, -2, 2, 6); tiles(SX, SY, 0, at='sun room'); tiles(SX, SY, 8, 'coffer', 'sun room'); run('N', 8, SX, 0, 'wall', 'sun room', alt='wall-niche', every=2); run('S', -8, SX, 0, 'wall', 'sun room', alt='wall-niche', every=2); run('E', 92, SY, 0, 'wall', 'sun room')
for x in (77.3, 90.8):
    for y in (-6.8, 6.8): put('pier', x, y, 0, 0, 'sun room')
put('altar', 88.4, 0, 0, 0, 'sun room'); put('scale', 84.6, 0, 0, 90, 'sun room'); put('scale-beam', 84.6, 0, 2.15, 90, 'sun room', part='scale-beam'); [put('fire-bowl', 88, 4.6 * s, 0, 0, 'sun room', fire=1) for s in (-1, 1)]; [put('stela', 90.95, 3 * s, 0, -90, 'sun room') for s in (-1, 1)]; [put('jar', *q, 0, R.randrange(360), 'sun room') for q in ((79.4, -5.2), (80.2, -5.8), (79.6, 5.4), (82.6, 6.1))]
# --- the passage
for x in (12, 8, 4, 0): put('vault', x, -2, 12, 90, 'passage')
put('wall', -2.4, -2, 12, 90, 'passage'); put('fire-bowl', 7, -.95, 12, 0, 'passage', fire=1, s=[.6, .6, .8]); [put('jar', *q, 12, R.randrange(360), 'passage') for q in ((3, -3.1), (3.6, -2.95), (10.5, -.95))]
# --- the wheel works
WX, WY = list(range(32, 53, 4)), (20, 24, 28, 32, 36); tiles(WX, WY, 0, at='works'); tiles(WX, WY, 12, 'coffer', 'works', skip=((48, 36), (52, 36))); [put('coffer', x, 35, 12, 0, 'works', s=[1, .5, 1]) for x in (48, 52)]      # the last cog goes on up through a slot
for z, k in ((0, 'wall'), (8, 'relief')): run('N', 38, WX, z, k, 'works'); run('W', 30, WY, z, k, 'works'); run('E', 54, WY, z, k, 'works'); run('S', 18.36, WX, z, k, 'works', skip=(44, 48) if z == 0 else ())
# the train. All teeth have one size (tools/regear.py), two cogs stand as far apart as their teeth say; deep/works.js has the same places and turns them until tooth meets gap
for n, p, x, z in (('pinion', 'cog-wood-16', 38, 2.9), ('sun', 'cog-stone-36', 42.801, 5.1815), ('out', 'cog-bronze-10', 47.8145, 2.1609), ('up-1', 'cog-bronze-16', 49.0667, 4.5052), ('up-2', 'cog-wood-16', 49.6357, 7.7264), ('up-3', 'cog-bronze-16', 49.7504, 10.9955)): put(p, x, 36.6, z, 0, 'works', part='train-' + n)
put('shaft', 38, 26.4, 2.9, 0, 'works', s=[1, 20.5, 1], part='shaft'); [put('peg', x, 36.75, z, 0, 'works') for x, z in ((45.9814, 2.0011), (49.4138, 1.8209), (42.801, 5.1815), (47.8145, 2.1609), (49.0667, 4.5052), (49.6357, 7.7264), (49.7504, 10.9955))]
# the long axle needs holding up: a stone ring where it comes through the wall and two posts under it
put('peg', 38, 19.5, 2.9, 180, 'works'); [put('pier-short', 38, y, 0, 0, 'works', s=[.5, .5, .663]) for y in (22.6, 34.0)]
# spare cogs: the smallest waits on a post, the right one leans at the wall, the big one was dropped; an old wooden one stands behind it
put('valve', 33.4, 27.6, 0, 0, 'works'); put('cog-wood-16', 52.85, 22.3, 1.755, -90, 'works', roll=11.25, tilt=-12)
for n, p, x, y, z, a, e in (('small', 'cog-bronze-6', 33.4, 27.6, .885, 30, dict(lie=1)), ('medium', 'cog-bronze-8', 31.07, 31.2, .915, 84, dict(tilt=-14, roll=22.5)), ('large', 'cog-bronze-11', 51.2, 25.4, .195, 0, dict(lie=1))): put(p, x, y, z, a, 'works', part='loose-' + n, **e)
put('fire-bowl', 41.7, 21.1, 0, 0, 'works', fire=1); put('fire-bowl', 32, 36, 0, 0, 'works', fire=1); put('fire-bowl', 51.9, 32.6, 0, 0, 'works', fire=1)
# --- the sunken columns
CX, CY = list(range(44, 69, 4)), (-20, -24, -28, -32, -36); tiles(CX, CY, -4, at='columns'); tiles(CX, CY, 4, 'coffer', 'columns'); run('S', -38, CX, -4, 'wall', 'columns', alt='wall-niche', every=3); run('W', 42, CY, -4, 'wall', 'columns'); run('E', 70, CY, -4, 'wall', 'columns'); run('N', -18.36, [c for c in CX if c not in (60, 64)], -4, 'wall', 'columns')
for x in (46, 52, 58, 68):
    for y in (-22, -28, -34): put('column-broken' if (x, y) in ((52, -34), (68, -28)) else 'column-mask' if (x + y) % 4 == 0 else 'column', x, y, -4, R.choice((0, 90, 180, 270)), 'columns')
put('floor-tile', 62, -20, 0, 0, 'columns'); put('stairs', 62, -22, -4, 0, 'columns'); [put('edge', 60, -20, 0, -90, 'columns'), put('edge', 64, -20, 0, 90, 'columns')]
# --- things that fell or were left
# every upright piece carries something: two totem columns rise from the pool beside the island, square to the hall, each with a fire bowl on top
for y in (-6.4, 6.4): put('column-totem', 36.6, y, -7.0, 90, 'props'); put('fire-bowl', 36.6, y, 1.0, 0, 'lights', fire=1)
for p, x, y, z, a in (('rubble', 51.5, -14.5, -4, 270), ('jar', 45.55, -16.75, 0, 0), ('jar', 44.95, -16.95, 0, 90), ('jar', 45.35, -16.1, 0, 20), ('jar', 16, 4.6, 12, 0), ('jar', 16.7, 5, 12, 60)): put(p, x, y, z, a, 'props')
for x, y, z in ((47, -16.9, 0), (41.4, -11.2, 0), (15.4, 1.9, 12), (15.4, -5.9, 12)): put('fire-bowl', x, y, z, 0, 'lights', fire=1)
for q in L:      # no window niche in a wall that has another room right behind it
    if q['p'] == 'wall-niche' and q['at'] == 'hall' and q['z'] == 0 and ((q['y'] == 18 and 30 < q['x'] < 54) or (q['y'] == -18 and q['x'] > 42)): q['p'] = 'wall'
# --- what has grown there since. The big roots are grown on these very stones, so they stand at the origin
for p in ('root-wall', 'root-south', 'root-door', 'root-balcony', 'root-column', 'root-grip'): put(p, 0, 0, 0, 0, 'grown')
for x, y, z, a, s in ((47.9, 2.2, 28.3, 20, 1.5), (40.3, -2.6, 28.3, 130, 1.25), (45.2, -4.6, 28.3, 250, 1.0), (43, 4.7, 28.3, 80, .8), (26, 6, 28, 10, 1.1), (59, -8, 28, 200, 1.2), (47.5, -30.5, 4.1, 0, .72), (64.5, -33, 4.1, 100, .6), (35, 27, 12.1, 60, .8)): put('root-hang', x, y, z, a, 'grown', s=[s, s, s])
for p, x, y, z, a, s in (('vine-low', 22.2, 1.6, 11.98, 90, 1), ('vine-low', 22.2, -8.2, 11.98, 90, 1.1), ('vine', 22.2, -4.6, 11.98, 90, .9), ('vine', 18, 5.95, 11.98, 180, .8), ('vine', 22, 15.95, 19.95, 0, 1.2), ('vine-low', 30, 15.95, 19.95, 0, 1.3), ('vine', 37, 15.95, 19.95, 0, 1.0), ('vine', 55.5, 15.95, 19.95, 0, 1.3), ('vine', 27, -15.95, 19.95, 180, 1.3), ('vine-low', 34, -15.95, 19.95, 180, 1.2), ('vine', 45, -15.95, 19.95, 180, 1.4), ('vine', 58, -15.95, 19.95, 180, 1.1), ('vine-low', 66, -15.95, 19.95, 180, 1.2), ('vine', 67.95, -12.6, 19.95, -90, 1.2), ('vine-low', 67.95, 12.6, 19.95, -90, 1.2), ('vine', 16.05, 10, 19.95, 90, 1.2), ('vine-low', 16.05, -10, 19.95, 90, 1.2), ('vine-low', 16.4, 14.2, 10.75, 0, .9), ('vine', 31, 14.2, 10.75, 0, .8), ('vine-low', 56.4, 5, -.05, -90, .45), ('vine-low', 45.4, -10.4, -.05, 0, .45)): put(p, x, y, z, a, 'grown', s=[s * g for g in (1.7, 1.7, 1.55 if z > 15 else .95)])
for x, y, z, a, s in ((30, 2.6, -4.1, 20, 2.35), (33.4, -3.6, -4.1, 140, 2.2), (60.4, 13, -4.1, 70, 2.3), (47, -31.5, -4.1, 200, 2.3), (66, -24.2, -4.1, 300, 2.4), (54.8, 7.6, -4.1, 10, 2.2)): put('boulder', x, y, z, a, 'grown', s=[round(s * 1.3, 2), round(s * 1.3, 2), round(s * 1.75, 2)])      # tall enough to stay out of the water when the pool is high: mushrooms stand on them, and they do not grow under water
for p, x, y, z, a, s in (('big', 30.1, 2.7, -.07, 40, 2.3), ('small', 29.6, 3.3, -.1, 90, 1.5), ('small', 33.5, -3.5, -.39, 90, 3.0), ('big', 60.4, 13, -.2, 200, 2.0), ('big', 47, -31.5, -.2, 10, 2.2), ('big', 66, -24.2, -.02, 120, 2.0), ('small', 54.8, 7.6, -.36, 0, 2.8), ('big', 58.4, -14.38, 0, 220, 2.1), ('small', 60.59, -15.2, 0, 20, 2.4), ('small', 57.6, -12.4, 0, 20, 1.6), ('big', 66.4, 7.86, 0, 60, 1.7), ('small', 63.99, 9.0, 0, 60, 2.0), ('small', 46.99, -11.2, 0, 0, 1.7), ('small', 40.86, 6.03, 0, 90, 1.6), ('small', 47.63, 6.2, 0, 40, 1.4), ('big', 31.6, 19.9, 0, 150, 1.8), ('small', 52.7, 36.4, 0, 0, 2.4), ('big', 15.4, -16.4, 12, 320, 1.5), ('small', 15.23, -14.0, 12, 320, 1.8), ('small', 20.19, 3.6, 12, 80, 1.3), ('big', 26, 16.4, 20.1, 0, 1.3), ('small', 36.18, 16.13, 20.1, 0, 2.4), ('small', 53.11, 16.7, 20.1, 50, 2.6), ('big', 43.81, -16.11, 20.1, 50, 1.4), ('small', 31.73, -16.09, 20.1, 50, 2.6), ('small', 60.5, -19.15, 0, 30, 1.2)): (lambda k, s: put(k, x, y, z, a, 'grown', s=[s, s, s]))(*(('shrooms-tall' if (x + y) % 2 < 1 else 'shrooms-wide', round(s * .95, 2)) if p == 'big' else ('shrooms-wide', round(s * .5, 2)) if s >= 2.4 else ('shrooms-few', round(s * 1.0, 2))))
for q in L:      # on a boulder the patch of moss hangs down over the round stone (deep/main.js bends it)
    if q['p'] in ('shrooms-tall', 'shrooms-wide') and any(b['p'] == 'boulder' and math.hypot(b['x'] - q['x'], b['y'] - q['y']) < 1.2 for b in L): q['p'] += '-rock'
# a plain dark sheet behind every wall, so that a joint between stones shows stone and not the void
HIGH = {'wall': (8, .52), 'wall-niche': (8, 1.2), 'relief': (4, .52), 'edge': (4.2, .52), 'spout': (4, .52)}
for q in [q for q in L if q['p'] in HIGH and not (q['at'] == 'works' and q['y'] == 18.36) and not (q['at'] == 'columns' and q['y'] == -18.36)]:      # the hall's own backing serves the shared walls; .36 keeps the hall's stones from coming through
    h, b = HIGH[q['p']]; a = -q['a'] % 360; s, c = {0: (0, 1), 90: (-1, 0), 180: (0, -1), 270: (1, 0)}[a]; put('backing', q['x'] - s * b, q['y'] + c * b, q['z'] - (4.2 if q['p'] == 'edge' else 0) - .1, q['a'], q['at'], s=[round(1.02 * q.get('s', [1])[0], 3), 1, h])
import temple_mix; before = temple_mix.alike(L); temple_mix.mix(L); [put(k, 76, y, z, t, 'god') for y, t in ((10, 0), (-10, 180)) for z, k in ((0, 'wall-worn'), (8, 'relief-two'), (12, 'wall'))]; print('neighbours alike:', before, '->', temple_mix.alike(L))
# clay pots in small groups beside the fires (deep/clay.js moves them to the nearest clear spot)
for i, (x, y, z) in enumerate(((42.7, -11.6, 0), (43.0, -10.7, 0), (61.1, -7.0, 0), (61.2, 6.8, 0), (60.6, 7.4, 0), (40.3, 20.5, 0), (39.6, 21.1, 0), (33.4, 36.2, 0), (34.0, 35.5, 0), (33.1, 34.8, 0), (51.5, 34.0, 0), (52.2, 34.6, 0), (42.2, -12.4, 0), (15.3, 3.3, 12), (15.3, -7.3, 12), (16.1, -7.6, 12), (86.5, 5.5, 0), (89.5, -5.7, 0), (86.6, -5.5, 0))): put('jar', x, y, z, i * 137 % 360, 'pots')
# --- the low arch and the raft behind it (puzzle 3, deep/raft.js). Added after the walls are mixed, so every other wall keeps its look
gone = lambda q: (q['p'].startswith(('wall', 'edge')) and q['a'] == 180 and q['y'] == -18 and q['z'] == 0 and q['x'] in (52, 56)) or (q['p'].startswith('wall') and q['y'] == -18.36 and 50 < q['x'] < 58) or (q['p'] == 'backing' and q['y'] == -18.52 and q['z'] < 7 and q['x'] in (52, 56)); n = len(L); L[:] = [q for q in L if not gone(q)]; assert n - len(L) == 9 or print('the wall by the low arch changed:', n - len(L))
put('low-arch', 54, -18, 0, 0, 'columns')
for i, y in enumerate((-21, -25, -29)): put('floor-tile', 55, y, -1.15, 90 * (i % 4), 'columns')      # the slip the raft lies on: 15 cm of water over it when the pool is low
for y in (-21, -25, -29): put('edge', 53, y, -1.15, -90, 'columns'); put('edge', 57, y, -1.15, 90, 'columns')
put('edge', 55, -31, -1.15, 0, 'columns')
put('causeway', 58.35, -19.6, -.05, 0, 'columns', s=[.82, .62, 1])      # from the landing to the slip
RS = [.72, .9, 1.15]; MS = .755; MZ = .9505; RX, RY = 54.4, -25.4; put('raft', RX, RY, -1.15, 0, 'raft', part='raft', s=RS); put('mirror-stand', RX, RY, -.161, 90, 'raft', part='raft-stand', s=[MS, MS, MZ]); put('floor-tile', RX, RY, -.158, 90, 'raft', part='raft-bed', s=[.40, .27, 1.2]); put('mirror', RX, RY, -.161 + 1.95 * MZ, 90, 'raft', part='raft-mirror', tilt=-62, s=[MS] * 3)      # its tilt is fixed, too high for the god's eyes on a level raft (puzzle 4, deep/beams.js); as high as before, so it still just misses the arch
put('column-totem', 25.4, 9.6, -4.0, 90, 'props'); put('fire-bowl', 25.4, 9.6, 4.0, 0, 'lights', fire=1)      # beside the fall: it lights the water, the channel and both gates from below
for x, y, a, s in ((22.2, 14.26, 200, .85), (28.22, 14.24, 160, 1.0)): put('shrooms-tall', x, y, 10.93, a, 'grown', s=[s, s, s])      # on the rim of the channel, one beside each gate: they show what the valves do
put('fire-bowl', 20, 17.6, 13.74, 0, 'lights', fire=1, s=[.7, .7, .6])      # in the niche over the water gates: without it the first puzzle happens in the dark
put('fire-bowl', 57.6, -19.05, -.024, 0, 'lights', fire=1, s=[.6, .6, .8]); put('fire-bowl', 63.45, -20.95, 0, 0, 'lights', fire=1, s=[.6, .6, .8])      # one shows the way through the arch from the hall
for x in (51.5, 55.3): put('mooring', x, -1.62, -.05, 180, 'paths')      # where the raft belongs: at the path between the island and the god
for i, (x, y, z) in enumerate(((63.45, -18.9, 0), (63.45, -19.7, 0), (62.6, -21.4, 0), (64.7, -15.5, 0), (59.6, -16.6, 0), (64.6, -16.5, 0))): put('jar', x, y, z, i * 97 % 360, 'pots')
# --- the idol on the scale (puzzle 5, deep/scales.js knows these places). Also added last, so nothing else changes its look
for q in L:
    if q['p'] == 'wall-niche' and q['at'] == 'sun room' and (q['x'], q['y']) == (82, 8): q['p'] = 'wall'      # the spout sits in this wall
    if q['p'] == 'jar' and (q['x'], q['y']) == (82.6, 6.1): q['x'], q['y'] = 85.0, 6.5
    if q['p'] == 'jar' and (q['x'], q['y']) in ((79.4, -5.2), (86.5, 5.5)): q['kind'] = 'tripod'      # two wide bowls are always in here
put('spout', 82, 8, 2.05, 0, 'sun room', s=[.5, 1, .5]); put('fire-bowl', 82, 6.3, 0, 0, 'sun room', s=[.8, .8, .65], part='basin')
for y in (-3.271, 3.271): put('gear-sun', 76.27, y, 6.112, 90, 'sun room', s=[.17, .17, .17], part='sun-port')      # over the door: here the light of the god's eyes comes out
put('gear-sun', 91.36, 0, 5.1, -90, 'sun room', s=[.25, .25, .25], part='sun-lock')      # over the altar: while it is lit the door stays open
put('mooring', 84.6, -1.45, 1.15, 90, 'sun room', s=[.9, .9, .72], part='scale-weight')      # the stone the idol is weighed against
# --- the way out (puzzle 6, deep/flood.js knows these places). The pool runs off through an outlet in the north wall; its sill is the low water line. A stone disc can close it, and a small sun over it says whether it does
out = lambda q: q['y'] == 18 and q['p'] == 'wall-wide-b' and q['x'] == 62 and q['z'] == 0 or q['p'] == 'backing' and q['y'] == 18.52 and q['x'] in (60, 64) and q['z'] == -.1; n = len(L); L[:] = [q for q in L if not out(q)]; assert n - len(L) == 3, 'the wall by the outlet changed'
for q in L:
    if q['x'] in (60, 64) and (q['p'] == 'edge' and q['y'] == 18 and q['z'] == 0 or q['p'] == 'backing' and q['y'] == 18.52 and q['z'] == -4.3): q['z'] = round(q['z'] - 1, 3)
    if q['at'] == 'passage' and q['x'] < -2: q['part'] = 'end-wall'      # the slab at the entrance, and the dark sheet behind it
# the round door runs in a slot: masonry close behind it and at both ends, and the way round the god ends at a wall, so nobody sees the door from behind
for y, s in ((-6.2, 1), (-3.2, .5), (3.2, .5)): put('wall', 74.68, y, 0, -90, 'god', s=[s, 1, 1])
for y in (-7.9, 4.2): put('pier', 73.5, y, 0, 0, 'god')
for y, k in ((-8.6, 'wall-worn'), (8.6, 'wall-big')): put(k, 71.0, y, 0, -90, 'god')
put('doorway', 62, 18, -1, 0, 'outlet', s=[1, 1, 1.125]); put('sun-door', 62, 19.8, -1, 0, 'outlet', part='outlet-door', s=[1, .8, .9])
for y in (22.45, 26.4): put('vault', 62, y, -1.1, 0, 'outlet', s=[1, 1, 1.05])
[put('shaft', 62 + .6 * i, 17.5, 1.1, 0, 'outlet', lie=1, s=[.22, 4.6, .22]) for i in (-1.5, -.5, .5, 1.5)]      # bars: water passes, people do not
put('gear-sun', 62, 17.32, 8.9, 0, 'outlet', s=[.25, .25, .25], part='sun-outlet')
for y, k in ((6, 'wall-big'), (-6, 'wall-small')): put(k, 76.2, y, 0, 90, 'sun room'); put('backing', 75.7, y, -.1, 90, 'sun room', s=[1.02, 1, 8])      # beside the door; without them one looked into a black slot
# stones that fell out of worn walls lie where they fell
for x, y, a, k in ((79.7, 6.95, 200, .30), (31.3, 21.7, 80, .34), (66.6, -16.7, 20, .36)): put('rubble', x, y, 0, a, 'fallen', s=[k, k, k])
# over the works' door the hall's sheet showed through the joints, blue from the light on its far side: the works get their own in front of it
[put('backing', x, 18.56, 7.4, 180, 'works', s=[1.02, 1, 5.6]) for x in (32, 36, 40, 44, 48, 52)]
for q in L:      # the sun room's sheets reach up behind its ceiling
    if q['p'] == 'backing' and q['at'] == 'sun room' and q['z'] == -.1 and q['s'][2] == 8 and q['x'] > 77: q['s'] = [1.02, 1, 9.1]
put('backing', 40, 19.24, 11.88, 180, 'works', s=[1.04, 1, 1.4])      # and one for the hall's niche, which reaches deeper
# dark sheets under the floors, over the ceilings and round the passage: a joint shows stone and never the void
def sheet(x0, x1, y0, y1, z, at): put('backing', (x0 + x1) / 2, y0, z, 0, at, lie=1, s=[(x1 - x0) / 4, 1, y1 - y0])
for x0, x1, y0, y1, z0, z1, at in ((-2.6, 14.4, -4.6, .6, 11.55, 16.5, 'passage'), (75.4, 92.6, -8.6, 8.6, -.45, 8.98, 'sun room'), (29.5, 54.5, 18.4, 38.6, -.45, 0, 'works'), (41.5, 70.5, -38.6, -18.4, -4.45, 4.98, 'columns')): sheet(x0, x1, y0, y1, z0, at); z1 and sheet(x0, x1, y0, y1, z1, at)
sheet(29.5, 46, 18.4, 38.6, 12.98, 'works'); sheet(46, 54.5, 18.4, 36, 12.98, 'works'); sheet(46, 54.5, 35.9, 38.6, 15.6, 'works'); sheet(14, 70, -18.6, 18.6, -4.45, 'hall'); sheet(70, 78, -10.6, 10.6, 20.98, 'god'); sheet(56.6, 76, -18, 9.9, -.45, 'god')
for x0, x1, y0, y1 in ((13.4, 38.2, -18.6, 18.6), (49.8, 70.6, -18.6, 18.6), (38.2, 49.8, -18.6, -5.8), (38.2, 49.8, 5.8, 18.6)): sheet(x0, x1, y0, y1, 28.98, 'hall')
for y in (-4.6, .6): put('backing', 5.9, y, 11.55, 0, 'passage', s=[4.25, 1, 4.95])
put('backing', 50.25, 35.95, 12.3, 0, 'works', s=[2.13, 1, 3.3]); put('backing', 50.25, 38.6, 11.9, 0, 'works', s=[2.13, 1, 3.7]); [put('backing', x, 37.3, 12.3, 90, 'works', s=[.68, 1, 3.3]) for x in (46, 54.5)]
json.dump(dict(water=-1, items=L), open(sys.argv[1], 'w'), separators=(',', ':')); import collections; c = collections.Counter(q['p'] for q in L); print(len(L), 'items;', dict(c.most_common()))
