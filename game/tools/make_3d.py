"""One picture of an object in, one 3D shape out, with Direct3D-S2 (MIT) and DINOv2 (Apache 2.0) on this machine.

  Z:/Work/direct3d-env/venv/Scripts/python.exe game/tools/make_3d.py cut.png out.glb [--steps 30] [--seed 0] [--fine]

The picture needs a transparent background. The shape has no colour; paint_asset.py adds that.
The published code wants flash_attn and a compiled distance tool, which are not available on Windows, so plain
PyTorch versions of the few calls it makes are defined here. --fine adds the 1024 pass (needs more memory).
"""
import os, sys, types, time, math, argparse
A = argparse.ArgumentParser(); A.add_argument('image'); A.add_argument('out'); A.add_argument('--steps', type=int, default=30); A.add_argument('--seed', type=int, default=0); A.add_argument('--fine', action='store_true'); A.add_argument('--faces', type=int, default=200000)
A = A.parse_args()
CODE = os.environ.get('DIRECT3D_CODE', 'Z:/Work/gitHub/comfyUI-direct3d-s2'); MODELS = os.environ.get('MODELS', 'Z:/Work/models'); DINO = os.environ.get('DINO_CODE', 'Z:/Work/direct3d-env/dinov2-code')
os.environ.update(ATTN_BACKEND='sdpa', SPARSE_ATTN_BACKEND='flash_attn')
import torch, numpy as np, trimesh, diffusers.utils.import_utils   # diffusers first: it looks for the real flash_attn
import torch.nn.functional as F
from PIL import Image

def heads(q, k, v):
    """Heads first; a key head shared by several query heads is repeated."""
    q, k, v = (t.transpose(-3, -2) for t in (q, k, v)); r = q.shape[-3] // k.shape[-3]
    return (q, k, v) if r == 1 else (q, k.repeat_interleave(r, -3), v.repeat_interleave(r, -3))

def attend(q, k, v, **_): return F.scaled_dot_product_attention(*heads(q, k, v)).transpose(-3, -2).contiguous()

def varlen(q, k, v, cq, ck, mq=None, mk=None, causal=False, return_attn_probs=False, **_):
    cq, ck = cq.tolist(), ck.tolist(); lq, lk = np.diff(cq), np.diff(ck)
    if len(lq) == 1: out = attend(q[None], k[None], v[None])[0]
    else:                                                                    # many small windows: padded, in batches of similar length
        out = torch.empty_like(q); order = np.argsort(lq); i = 0
        while i < len(order):
            n = 1
            while i + n < len(order) and (n + 1) * int(lq[order[i + n]]) <= 65536: n += 1
            part = order[i:i + n]; i += n; Q, K = int(lq[part].max()), int(lk[part].max())
            iq = torch.zeros(n, Q, dtype=torch.long); ik = torch.zeros(n, K, dtype=torch.long); ok = torch.zeros(n, K, dtype=torch.bool); oq = torch.zeros(n, Q, dtype=torch.bool)
            for j, w in enumerate(part): iq[j, :lq[w]] = torch.arange(cq[w], cq[w + 1]); oq[j, :lq[w]] = True; ik[j, :lk[w]] = torch.arange(ck[w], ck[w + 1]); ok[j, :lk[w]] = True
            iq, ik, ok, oq = (t.to(q.device) for t in (iq, ik, ok, oq))
            o = F.scaled_dot_product_attention(*heads(q[iq], k[ik], v[ik]), attn_mask=ok[:, None, None, :]).transpose(1, 2); out[iq[oq]] = o[oq]
    if not return_attn_probs: return out
    lse = torch.empty(q.shape[1], q.shape[0], device=q.device); s = 1 / math.sqrt(q.shape[-1])
    for w in range(len(lq)):
        Q, K, _ = heads(q[cq[w]:cq[w + 1]], k[ck[w]:ck[w + 1]], k[ck[w]:ck[w + 1]])
        for a in range(0, Q.shape[1], 4096): lse[:, cq[w] + a:cq[w] + a + min(4096, Q.shape[1] - a)] = torch.logsumexp(Q[:, a:a + 4096].float() @ K.float().transpose(1, 2) * s, -1)
    return out, lse, None

def module(name, **k): m = types.ModuleType(name); m.__dict__.update(k); sys.modules[name] = m; return m
module('flash_attn', flash_attn_func=attend, flash_attn_varlen_func=varlen, flash_attn_qkvpacked_func=lambda t, **_: attend(*t.unbind(-3)), flash_attn_kvpacked_func=lambda q, t, **_: attend(q, *t.unbind(-3)),
       flash_attn_varlen_qkvpacked_func=lambda t, c, m=None, **_: varlen(*t.unbind(-3), c, c), flash_attn_varlen_kvpacked_func=lambda q, t, c, d, m=None, n=None, **_: varlen(q, *t.unbind(-3), c, d))
module('udf_ext'); module('utils3d'); module('igraph'); module('pyvista'); module('pymeshfix', _meshfix=None)   # hole filling, not used here

def hub(repo, name, pretrained=True, **k):
    sys.path.insert(0, DINO); from dinov2.hub.backbones import dinov2_vitl14_reg
    net = dinov2_vitl14_reg(pretrained=False); net.load_state_dict(torch.load(MODELS + '/dinov2/dinov2_vitl14_reg4_pretrain.pth', map_location='cpu', weights_only=True)); return net
torch.hub.load = hub

sys.path.append(CODE)
import direct3d_s2.pipeline as P

def cells(mesh, size=1024, factor=8):
    """Blocks of 8 voxels within 4 voxels of the surface."""
    n = min(int(mesh.area * size * size / 4 * 2), 30_000_000); p = torch.from_numpy(trimesh.sample.sample_surface(mesh, n, seed=1)[0]).float().cuda(); p = (p * .5 + .5) * size
    o = torch.tensor([[x, y, z] for x in (-4, 4) for y in (-4, 4) for z in (-4, 4)], device='cuda'); c = torch.unique(torch.cat([torch.unique(((p + d).floor().long() // factor).clamp(0, size // factor - 1), dim=0) for d in o]), dim=0)
    return torch.cat([torch.zeros_like(c[:, :1]), c], 1)
P.mesh2index = cells
P.direct3ds2_path = MODELS + '/direct3d-s2'

t = time.time(); pipe = P.Direct3DS2Pipeline('cuda'); pipe.init_config('local', 'direct3d-s2-v-1-1', False)
im = Image.open(A.image).convert('RGBA'); index = pipe.generate_dense(im, 50, 7.0, .1, A.seed); index = index if torch.is_tensor(index) else torch.as_tensor(index)
print('rough form', tuple(index.shape), round(time.time() - t), 's', flush=True)
mesh = pipe.refine_dense_512(im, index, A.steps, 7.0, False, .2, A.seed); print('shape', len(mesh.faces), 'faces', round(time.time() - t), 's', flush=True)
if A.fine: mesh.export(A.out.replace('.glb', '-512.glb')); mesh = pipe.refine_1024(im, mesh, 15, 7.0, False, .2, A.seed, 60000, .95); print('fine', len(mesh.faces), 'faces', round(time.time() - t), 's', flush=True)
if len(mesh.faces) > A.faces: import fast_simplification as fs; v, f = fs.simplify(np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces, np.int32), 1 - A.faces / len(mesh.faces)); mesh = trimesh.Trimesh(v, f)
mesh.export(A.out); print(A.out, len(mesh.faces), 'faces, closed', mesh.is_watertight, 'size', np.round(mesh.extents, 2), 'most memory', round(torch.cuda.max_memory_allocated() / 2**30, 1), 'GB')
