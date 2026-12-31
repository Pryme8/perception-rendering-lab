"""Traces and stores the light of assets/hearth (see bake_hearth.rs).   python tools/bake_hearth.py [rays] [threads]      needs rustc"""
import json, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage
G = Path(__file__).resolve().parent.parent; D = G / "assets/hearth"; J = json.loads((D / "shrine.json").read_text()); A = J["atlas"]; VOL = [64, 48, 64]; rays, threads = [int(v) for v in (sys.argv[1:] + ["64", "8"][len(sys.argv) - 1:])[:2]]
SP = [[J["fire"][k] + q[k] for k in range(3)] + [q[3]] for q in ([0, .22, 0, .17], [-.09, .62, -.03, .15], [.08, 1.04, .03, .14])]; T = Path(tempfile.mkdtemp()); exe = T / "bake.exe"; subprocess.run(["rustc", "-O", "--edition", "2021", "-C", "target-cpu=native", "-o", str(exe), str(G / "tools/bake_hearth.rs")], check=True, stderr=subprocess.DEVNULL); t0 = time.time()
print(subprocess.run([str(exe), str(D / "shrine.bin"), str(T / "o.raw"), *map(str, (J["verts"], J["stride"], J["indices"], A, rays, threads)), *[str(m[0]) for m in J["mean"]], "--", *[str(v) for q in SP for v in q], *map(str, J["lo"] + J["hi"] + VOL)], check=True, capture_output=True, text=True).stdout.strip(), f"{time.time() - t0:.1f} s")
o = np.fromfile(T / "o.raw", np.float32).reshape(-1, 7); m = o[:A * A].reshape(A, A, 7); near = ndimage.distance_transform_edt(m[..., 6] == 0, return_distances=False, return_indices=True); m = m[near[0], near[1]]; vis, bou = m[..., :3], m[..., 3:6]; top = float(np.quantile(bou[..., 0], .998))
save = lambda n, x, q: Image.fromarray(np.clip(x * 255 + .5, 0, 255).astype(np.uint8)).save(D / f"{n}.webp", quality=q, method=6)
save("seen", vis, 88); save("bounce", np.sqrt(np.clip(bou / top, 0, 1)), 88); X, Y, Z = VOL; v = o[A * A:, :3].reshape(Z, Y, X, 3); s = np.zeros((Y * 8, X * 8, 3)); [s.__setitem__((slice((z >> 3) * Y, (z >> 3) * Y + Y), slice((z & 7) * X, (z & 7) * X + X)), v[z]) for z in range(Z)]; save("air", s, 92)
(D / "light.json").write_text(json.dumps(dict(spots=SP, bounce=round(top, 4), vol=VOL))); print("brightest bounce", round(top, 3), [f.name + f" {f.stat().st_size / 1e6:.2f} MB" for f in D.iterdir()])
