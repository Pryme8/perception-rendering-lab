# Does "thread order" help lossless compression of neural-network weights?  See RESULTS.md.
# Run:  python -I thread/llm/weights_compare.py <model.safetensors> blocks|embed      (distilgpt2, F32)
import sys, json, zlib, lzma, math, struct
import numpy as np

def load(path):                      # safetensors: u64 header length, JSON header, raw tensors
    f = open(path, 'rb')
    n = struct.unpack('<Q', f.read(8))[0]
    assert 0 < n < 10_000_000
    head = json.loads(f.read(n)); base = 8 + n
    def get(name):
        t = head[name]; assert t['dtype'] == 'F32'
        a, b = t['data_offsets']; f.seek(base + a)
        return np.frombuffer(f.read(b - a), '<f4').reshape(t['shape'])
    return head, get

def thread(X, cosine):               # exact greedy nearest-unvisited walk, from row 0
    R = X.astype(np.float32).copy()
    if cosine: R /= np.linalg.norm(R, axis=1, keepdims=True) + 1e-30
    sq = np.einsum('ij,ij->i', R, R); ids = np.arange(len(R)); order = [0]; m = len(R); i = 0
    while m > 1:
        cur = R[i].copy(); m -= 1
        R[i] = R[m]; sq[i] = sq[m]; ids[i] = ids[m]            # swap-remove
        i = int(np.argmin(sq[:m] - 2 * (R[:m] @ cur))); order.append(int(ids[i]))
    assert len(set(order)) == len(X)
    return np.array(order)

def pc1(X):
    C = (X - X.mean(0)).astype(np.float64)
    v = np.linalg.eigh(C.T @ C)[1][:, -1]
    return np.argsort(C @ v, kind='stable')

# ---- lossless streams: u is an unsigned integer matrix, one neuron (or token) per row
def planes(u): return u.reshape(-1).view(np.uint8).reshape(-1, u.dtype.itemsize).T.tobytes()
def unplanes(b, dtype, shape):
    k = np.dtype(dtype).itemsize
    return np.ascontiguousarray(np.frombuffer(b, np.uint8).reshape(k, -1).T).reshape(-1).view(dtype).reshape(shape)
def diff(u, mode):
    if mode == 'none': return u
    d = u.copy()
    if mode == 'xor': d[1:] = u[1:] ^ u[:-1]
    else: d[1:] = u[1:] - u[:-1]                               # wraps
    if mode == 'zz':                                           # zigzag of the wrapped difference
        s = d.view('i%d' % u.dtype.itemsize)
        d = ((s << 1) ^ (s >> (8 * u.dtype.itemsize - 1))).view(u.dtype); d[0] = u[0]
    return d
def undiff(d, mode):
    if mode == 'none': return d
    if mode == 'zz':
        z = d; d = (z >> 1) ^ (0 - (z & 1)).astype(z.dtype); d[0] = z[0]
    if mode == 'xor': return np.bitwise_xor.accumulate(d, axis=0)
    return np.cumsum(d, axis=0, dtype=d.dtype)
def size(u, mode, split, codec):     # compressed bytes; every stream is decoded and compared
    d = diff(u, mode); raw = planes(d) if split else d.tobytes()
    c = zlib.compress(raw, 9) if codec == 'zlib' else lzma.compress(raw, preset=6)
    back = zlib.decompress(c) if codec == 'zlib' else lzma.decompress(c)
    got = unplanes(back, u.dtype, u.shape) if split else np.frombuffer(back, u.dtype).reshape(u.shape)
    assert np.array_equal(undiff(got.copy(), mode), u)
    return len(c)

def q8(a):                           # symmetric per-tensor int8 (lossy step; the coding after it is lossless)
    s = np.abs(a).max() / 127
    return np.clip(np.rint(a / s), -127, 127).astype(np.int8).view(np.uint8)
def bf16(a):                         # round-to-nearest-even float32 -> bfloat16
    u = a.copy().view(np.uint32)
    return ((u + 0x7fff + ((u >> 16) & 1)) >> 16).astype(np.uint16)

def nn_ratio(X):                     # mean nearest-neighbour distance / mean pair distance
    out = {}
    for name in ('euclid', 'cosine'):
        R = X.astype(np.float64)
        if name == 'cosine': R = R / np.linalg.norm(R, axis=1, keepdims=True)
        rng = np.random.default_rng(1)
        pick = rng.choice(len(R), min(len(R), 3072), replace=False)
        sq = np.einsum('ij,ij->i', R, R)
        D = np.maximum(sq[pick, None] + sq[None, :] - 2 * R[pick] @ R.T, 0)
        D[np.arange(len(pick)), pick] = np.nan
        if name == 'euclid': D = np.sqrt(D)
        else: D /= 2                                            # 1 - cos
        out[name] = float(np.nanmin(D, 1).mean() / np.nanmean(D))
    return out

def show(label, n, row): print(f'{label:34s}' + ''.join(f'  {k}={v / n:.4f}' for k, v in row.items()), flush=True)

def blocks(get):
    for L in (0, 2, 5):                                        # early, middle, late of 6
        p = f'transformer.h.{L}.mlp.'
        Wi = get(p + 'c_fc.weight').T; b = get(p + 'c_fc.bias'); Wo = get(p + 'c_proj.weight')   # Conv1D: [in,out]
        H = len(b); X = np.concatenate([Wi, b[:, None], Wo], 1); n = X.size
        Xq = np.concatenate([q8(Wi), q8(b)[:, None], q8(Wo)], 1)
        print(f'\n=== block {L}: {H} neurons x {X.shape[1]} = {n} weights; bytes per weight')
        print('NN / random-pair distance', nn_ratio(X))
        g = np.random.default_rng(2).standard_normal(X.shape) * X.std(0) + X.mean(0)
        print('  same, Gaussian noise with matched per-column mean and std', nn_ratio(g))
        print(f'ceiling for using a free order, log2(H!)/8 per weight: {math.lgamma(H + 1) / math.log(2) / 8 / n:.5f}')
        orders = {'original': np.arange(H), 'random': np.random.default_rng(0).permutation(H),
                  'thread euclid': thread(X, False), 'thread cosine': thread(X, True), 'PC1 sort': pc1(X)}
        x = np.random.default_rng(3).standard_normal((64, Wi.shape[1])).astype(np.float32)
        def mlp(o):
            h = x @ Wi[o].T + b[o]
            return (0.5 * h * (1 + np.tanh(math.sqrt(2 / math.pi) * (h + 0.044715 * h ** 3)))) @ Wo[o]
        y = mlp(orders['original'])
        print('function after reordering, max |diff| / max |y|:', float(max(np.abs(mlp(o) - y).max() for o in orders.values()) / np.abs(y).max()))
        for name, o in orders.items():
            u = X[o].copy().view(np.uint32)
            show(f'{name} | f32 zlib', n, {f'{"planes" if s else "plain"}{"" if m == "none" else "+" + m}': size(u, m, s, 'zlib')
                                           for s in (False, True) for m in ('none', 'xor', 'sub')})
            show(f'{name} | f32 lzma', n, {f'{"planes" if s else "plain"}{"" if m == "none" else "+" + m}': size(u, m, s, 'lzma')
                                           for s, m in ((False, 'none'), (True, 'none'), (True, 'xor'), (True, 'sub'))})
            uq = Xq[o].copy()
            for codec in ('zlib', 'lzma'):
                show(f'{name} | int8 {codec}', n, {('plain' if m == 'none' else m): size(uq, m, False, codec) for m in ('none', 'xor', 'sub', 'zz')})
            u16 = bf16(X)[o].copy()
            show(f'{name} | bf16(derived) zlib', n, {('planes' if m == 'none' else 'planes+' + m): size(u16, m, True, 'zlib') for m in ('none', 'xor', 'sub')})

def embed(get):
    X = get('transformer.wte.weight').copy(); V, n = len(X), X.size
    print(f'\n=== token embedding {X.shape} = {n} weights; bytes per weight')
    print('NN / random-pair distance (3072 sampled rows against all)', nn_ratio(X))
    print(f'permutation: log2(V!)/8 = {math.lgamma(V + 1) / math.log(2) / 8:.0f} bytes')
    Xq = q8(X)
    def run(name, o):
        perm = np.argsort(o).astype(np.uint16)[:, None]        # original row -> stored position
        cost = 0 if name == 'original' else min(len(zlib.compress(perm.tobytes(), 9)), size(perm, 'none', True, 'zlib'))
        S = X[o].copy(); assert np.array_equal(S[perm[:, 0]], X)
        u = S.view(np.uint32)
        print(f'{name}: permutation stored in {cost} bytes = {cost / n:.5f} per weight (added below)')
        show(f'{name} | f32 zlib', n, {k: size(u, m, s, 'zlib') + cost for k, m, s in
             (('plain', 'none', False), ('planes', 'none', True), ('planes+xor', 'xor', True), ('planes+sub', 'sub', True))})
        show(f'{name} | int8 zlib', n, {k: size(Xq[o].copy(), m, False, 'zlib') + cost for k, m in (('plain', 'none'), ('xor', 'xor'), ('sub', 'sub'), ('zz', 'zz'))})
    run('original', np.arange(V))
    run('random', np.random.default_rng(0).permutation(V))
    run('thread cosine', thread(X, True))
    run('thread euclid', thread(X, False))

head, get = load(sys.argv[1])
{'blocks': blocks, 'embed': embed}[sys.argv[2]](get)
