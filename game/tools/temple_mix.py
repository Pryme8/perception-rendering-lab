"""Mixes the wall and band versions: no two alike side by side or one above the other, and eight-metre pieces where no pillar stands on the seam."""
import math, random, collections
WALLS = {'wall': .8, 'wall-big': 1.1, 'wall-small': 1, 'wall-worn': .8, 'wall-sun': .42}; BANDS = {'relief': .7, 'relief-two': 1, 'relief-steps': 1, 'relief-plain': .9, 'relief-worn': .7, 'relief-mask': .7}; WIDE = {'wall': ('wall-wide', 'wall-wide-b'), 'relief': ('relief-wide',)}
SUNS = [(86, 8, 0), (86, -8, 0), (15.0, 0, 20), (36, -17.0, 20)]      # free of pillars: a pair in the sun room, one over the way in, one over the stair
def step(q, r):
    """How far r stands along the wall from q, if both are in the same row of the same wall."""
    a = math.radians(q['a']); u = (round(math.cos(a)), round(math.sin(a))); x, y = r['x'] - q['x'], r['y'] - q['y']
    return x * u[0] + y * u[1] if q['a'] == r['a'] and q['z'] == r['z'] and q['at'] == r['at'] and abs(x * u[1] - y * u[0]) < .1 else None
def mix(L, seed=12):
    R = random.Random(seed); count = collections.Counter(); order = sorted((q for q in L if q['p'] in ('wall', 'relief') and 's' not in q), key=lambda q: (q['at'], q['a'], q['z'], q['x'], q['y'])); posts = [q for q in L if q['p'] in ('pier', 'pier-short')]; gone = set(); done = []
    for q in order:
        if id(q) in gone: continue
        r = next((r for r in order if id(r) not in gone and r['p'] == q['p'] and step(q, r) is not None and abs(step(q, r) - 4) < .01), None)
        if r is None: continue
        x, y = (q['x'] + r['x']) / 2, (q['y'] + r['y']) / 2; pillar = q['z'] < 19.9 and any(math.hypot(x - p['x'], y - p['y']) < 1.7 and abs(p['z'] - q['z']) < 8.1 for p in posts)
        if pillar or R.random() > (.6 if q['p'] == 'wall' else .34): continue
        next_to = {d['p'] for d in done if math.hypot(x - d['x'], y - d['y']) < 8.6 and abs(d['z'] - q['z']) < 12.5}; free = [k for k in WIDE[q['p']] if k not in next_to]
        if not free: continue
        q['p'] = min(free, key=lambda k: count[k] + R.random()); count[q['p']] += 1; q['x'], q['y'] = round(x, 3), round(y, 3); gone.add(id(r)); done.append(q)
    for q in order:
        if id(q) in gone or q['p'] not in ('wall', 'relief'): continue
        bag = WALLS if q['p'] == 'wall' else BANDS; near = [(max(abs(q['x'] - r['x']), abs(q['y'] - r['y'])), r['p']) for r in done if abs(q['z'] - r['z']) < 12.5]; touch = [p for d, p in near if d < 6.1]; close = [p for d, p in near if d < 9]
        q['p'] = min(bag, key=lambda k: count[k] / bag[k] * .5 + 9 * (k in touch) + 2.5 * close.count(k) + R.random()); count[q['p']] += 1; done.append(q)
    for q in done:      # a carving in the middle of a wall must not stand behind a pillar
        if q['p'] not in ('wall-sun', 'relief-mask', 'relief-steps') or not any(math.hypot(q['x'] - p['x'], q['y'] - p['y']) < 2.6 and abs(p['z'] - q['z']) < 8.1 for p in posts): continue
        touch = [r['p'] for r in done if r is not q and max(abs(q['x'] - r['x']), abs(q['y'] - r['y'])) < 6.1 and abs(q['z'] - r['z']) < 12.5]
        q['p'] = min(('wall-big', 'wall-small', 'wall', 'wall-worn') if q['p'] == 'wall-sun' else ('relief-plain', 'relief-two', 'relief-worn', 'relief'), key=lambda k: (any(r['p'] == k and (d := step(q, r)) and abs(d) < 6.1 for r in done if r is not q), touch.count(k), count[k])); count[q['p']] += 1
    for x, y, z in SUNS:
        for q in done:
            if (q['x'], q['y'], q['z']) == (x, y, z) and q['p'] in WALLS: q['p'] = 'wall-sun'
    L[:] = [q for q in L if id(q) not in gone]
def alike(L):
    W = [q for q in L if q['p'].startswith(('wall', 'relief')) and q['p'] != 'wall-niche']; P = [(q, r) for q in W for r in W if (d := step(q, r)) and 0 < d < (4.1 + 2 * ('wide' in q['p']) + 2 * ('wide' in r['p']))]; return len(P), sum(q['p'] == r['p'] for q, r in P)
