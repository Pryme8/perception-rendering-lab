"""Compact wave packets: encode the Sponza page's 176-byte packets into a few dozen bytes, decode them back to the
renderer's float layout, and report sizes. The renderer is unchanged, so the picture score measures the format alone.

  python native/packet_format/pack.py <in.bin> <out.bin> <preset>        presets: see PRESETS
Input: native/dxr_bench/sponza_default_packets.bin (written by native/dxr_bench/export_browser_ref.mjs).
"""
import sys, zlib
import numpy as np

# bits per field: position (each axis), normal (each of 2), radius, strength, colour (r,g,b), uv in rectangle (each of 2),
# uv gradient (length, angle; two of each), cut plane (normal each of 2, distance; two planes)
PRESETS = {
    'exact':  None,                                                    # only drops redundant fields, keeps 32-bit floats
    'b30': dict(pos=16, nor=11, st=10, amp=6, col=(5, 6, 5), uv=12, glen=8, gang=10, cnor=8, cdist=8),
    'b26': dict(pos=15, nor=9,  st=8,  amp=5, col=(4, 4, 4), uv=10, glen=7, gang=8,  cnor=7, cdist=7),
    'b22': dict(pos=14, nor=8,  st=6,  amp=4, col=(3, 3, 3), uv=8,  glen=6, gang=7,  cnor=6, cdist=5),
    'b18': dict(pos=12, nor=6,  st=5,  amp=3, col=(2, 3, 2), uv=6,  glen=5, gang=6,  cnor=5, cdist=4),
}
HDR = 128

def oct_enc(n, bits):
    n = n / np.maximum(np.abs(n).sum(1, keepdims=True), 1e-20); p = n[:, :2].copy(); m = n[:, 2] < 0
    s = np.where(n[:, :2] >= 0, 1.0, -1.0); p[m] = ((1 - np.abs(n[:, 1::-1])) * s)[m]
    q = 2 ** bits - 1; return np.clip(np.round((p * .5 + .5) * q), 0, q).astype(np.uint32)
def oct_dec(e, bits):
    p = e / (2 ** bits - 1) * 2 - 1; z = 1 - np.abs(p).sum(1); m = z < 0; s = np.where(p >= 0, 1.0, -1.0)
    p2 = p.copy(); p2[m] = ((1 - np.abs(p[:, ::-1])) * s)[m]; v = np.column_stack([p2, z]); return v / np.linalg.norm(v, axis=1, keepdims=True)
def lin(x, lo, hi, bits):
    q = 2 ** bits - 1; e = np.clip(np.round((x - lo) / np.maximum(hi - lo, 1e-20) * q), 0, q).astype(np.uint32); return e, lo + e / q * (hi - lo)
def frame(n):                                   # a tangent frame both sides can rebuild from the normal
    a = np.where(np.abs(n[:, 2:3]) < .9, [[0., 0., 1.]], [[1., 0., 0.]]); t = np.cross(a, n); t /= np.linalg.norm(t, axis=1, keepdims=True); return t, np.cross(n, t)

def main(src, dst, preset):
    raw = open(src, 'rb').read(); n = int(np.frombuffer(raw, np.uint32, 1, 8)[0])
    P = np.frombuffer(raw, np.float32, n * 28, HDR).reshape(n, 28).astype(np.float64)
    U = np.frombuffer(raw, np.float32, n * 16, HDR + n * 112).reshape(n, 16).astype(np.float64)
    B = PRESETS[preset]; D, V, streams, bits = P.copy(), U.copy(), [], 0
    def add(e, b):
        nonlocal bits
        e = np.asarray(e); e = e.reshape(n, -1); bits += b * e.shape[1]; streams.extend((e[:, k], b) for k in range(e.shape[1]))
    p, nor, st = P[:, :3], P[:, 4:7], P[:, 3]
    rects, ri = np.unique(U[:, 12:16], axis=0, return_inverse=True); ri = ri.reshape(-1); rb = int(np.ceil(np.log2(len(rects))))
    if B:
        lo, hi = p.min(0), p.max(0); e, pd = lin(p, lo, (lo + (hi - lo).max()), B['pos']); add(e, B['pos'])
        e = oct_enc(nor, B['nor']); nd = oct_dec(e, B['nor']); add(e, B['nor'])
        e, l = lin(np.log(st), np.log(st.min()), np.log(st.max()), B['st']); sd = np.exp(l); add(e, B['st'])
        a = P[:, 9]; e, l = lin(np.log(a), np.log(a.min()), np.log(a.max()), B['amp']); ad = np.exp(l); add(e, B['amp'])
        thin = (P[:, 7] / st) < .135; add(thin, 1); add(P[:, 11] > 1.5, 1); add(P[:, 15] > .5, 1); add(U[:, 8], 5)
        c = np.sqrt(np.clip(P[:, 12:15], 0, None)); cd = np.empty_like(c)
        for k in range(3): e, cd[:, k] = lin(c[:, k], 0, 1, B['col'][k]); add(e, B['col'][k])
        add(ri, rb); r = rects[ri]
        for k in range(2): e, V[:, 3 + 4 * k] = lin(U[:, 3 + 4 * k], r[:, k], r[:, k + 2], B['uv']); add(e, B['uv'])
        t, b = frame(nd)
        for k in (0, 4):
            g = U[:, k:k + 3]; x, y = (g * t).sum(1), (g * b).sum(1); m = np.maximum(np.hypot(x, y), 1e-3)
            e, l = lin(np.log(m), np.log(1e-3), np.log(50.), B['glen']); add(e, B['glen'])
            q = 2 ** B['gang']; e = np.round((np.arctan2(y, x) / (2 * np.pi)) * q).astype(int) % q; add(e, B['gang'])
            an = e / q * 2 * np.pi; V[:, k:k + 3] = np.exp(l)[:, None] * (np.cos(an)[:, None] * t + np.sin(an)[:, None] * b)
        for o in (16, 20):
            N = P[:, o:o + 3]; L = np.linalg.norm(N, axis=1); on = L > 0; two = L > 1.5; un = np.where(on[:, None], N / np.maximum(L, 1e-9)[:, None], [[0, 0, 1.]])
            e = oct_enc(un, B['cnor']) * on[:, None]; ud = oct_dec(e, B['cnor'])
            d = ((un * p).sum(1) - P[:, o + 3] / np.maximum(L, 1e-9)) / st                     # distance from centre to cut, in radii
            ed, dd = lin(d, -1.8, 0.0, B['cdist']); add(on, 1); add(two, 1); add(e, B['cnor']); add(ed * on, B['cdist'])
            s = np.where(two, 2., 1.) * on; D[:, o:o + 3] = ud * s[:, None]; D[:, o + 3] = ((ud * pd).sum(1) - dd * sd) * s
        D[:, :3], D[:, 4:7], D[:, 3], D[:, 27], D[:, 9] = pd, nd, sd, sd, ad; D[:, 7] = sd * np.where(thin, .09, .18)
        D[:, 12:15] = cd ** 2; D[:, 24:27] = t
        print('position step %.2f mm, uv-rectangle table %d entries (%d bits)' % ((hi - lo).max() / (2 ** B['pos'] - 1) * 1e3, len(rects), rb))
        # size on disk: packets in Morton order, each field's differences stored byte by byte and deflated
        q = ((p - lo) / (hi - lo).max() * 1023).astype(np.uint64); m = np.zeros(n, np.uint64)
        for i in range(10):
            for k in range(3): m |= ((q[:, k] >> np.uint64(i)) & np.uint64(1)) << np.uint64(3 * i + k)
        od = np.argsort(m, kind='stable'); disk = rects.astype(np.float32).nbytes and len(zlib.compress(rects.astype(np.float32).tobytes(), 9))
        for e, bt in streams:
            v = np.diff(e[od].astype(np.int64), prepend=0) if bt > 1 else e[od].astype(np.int64)
            if bt == 1: disk += len(zlib.compress(np.packbits(v.astype(np.uint8)).tobytes(), 9)); continue
            z = ((v << 1) ^ (v >> 63)).astype(np.uint32); disk += sum(len(zlib.compress(((z >> s) & 255).astype(np.uint8).tobytes(), 9)) for s in range(0, bt + 1, 8))
        mem = (bits / 8 * n + rects.shape[0] * 16) / 1e6
        print('%s: %d bits = %.1f bytes a packet, %.2f MB in memory with the table (was %.2f); %.2f bytes a packet, %.2f MB on disk' % (preset, bits, bits / 8, mem, n * 176 / 1e6, disk / n, disk / 1e6))
    if B and bits <= 256:                       # the same fields as a 32-byte GPU buffer: header, packets, rectangle table
        W = np.zeros((n, 8), np.uint64); at = 0
        for e, bt in streams:
            v = e.astype(np.uint64) & np.uint64(2 ** bt - 1); w, s = at // 32, at % 32
            W[:, w] |= (v << np.uint64(s)) & np.uint64(0xffffffff)
            if s + bt > 32: W[:, w + 1] |= v >> np.uint64(32 - s)
            at += bt
        head = np.array([*lo, (hi - lo).max(), np.log(st.min()), np.log(st.max()), np.log(P[:, 9].min()), np.log(P[:, 9].max())], np.float32)
        r32 = rects.astype(np.float32); r32 = np.vstack([r32, np.zeros((len(r32) % 2, 4), np.float32)])
        with open(dst + '.packed', 'wb') as f: f.write(head.tobytes()); f.write(W.astype(np.uint32).tobytes()); f.write(r32.tobytes())
        print('packed buffer: 32 bytes a packet, %.2f MB with the table' % ((32 + n * 32 + r32.nbytes) / 1e6))
    with open(dst, 'wb') as f: f.write(raw[:HDR]); f.write(D.astype(np.float32).tobytes()); f.write(V.astype(np.float32).tobytes())

if __name__ == '__main__': main(*sys.argv[1:4])
