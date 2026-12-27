# A 32-byte wave packet

How small a packet can get before Sponza looks different. `pack.py` writes the page's packets with fewer bits; the native renderer of
`native/dxr_bench` draws them, unchanged except for the function that reads a packet. Pairs of figures are the courtyard and the colonnade.

    python native/packet_format/make_run.py        (needs native/dxr_bench built and run once; writes native/_pk32/, git-ignored)
    pwsh native/_pk32/build_and_run.ps1

| Format | Bytes in memory | Whole scene | On disk | Pixels off by more than 10/255 | Difference from the original | Same pixels as the triangles, five views |
|---|---:|---:|---:|---:|---:|---|
| Original | 176 | 61.1 MB | not coded | | | 92.21 / 88.39 / 94.66 / 94.18 / 81.35% |
| 30-byte fields, stored as 32 (read by the GPU) | 32 | 11.4 MB | 6.62 MB | 0.18 / 0.05% | 0.014 / 0.010 | 92.21 / 88.37 / 94.66 / 94.18 / 81.32% |
| 26-byte fields | 25.9 | 9.3 MB | 5.51 MB | 0.40 / 0.14% | 0.019 / 0.014 | 92.19 / 88.39 / 94.63 / 94.15 / 81.39% |
| 22-byte fields | 22.5 | 8.1 MB | 4.64 MB | 1.12 / 0.33% | 0.028 / 0.019 | 92.18 / 88.46 / 94.62 / 94.17 / 81.36% |
| 19-byte fields | 19.0 | 6.9 MB | 3.76 MB | 2.06 / 0.66% | 0.042 / 0.031 | 91.72 / 88.46 / 94.27 / 93.57 / 80.81% |
| Sponza as triangles, 16-byte vertices | | 4.65 MB | 1.16 MB | | | |

- Nothing useful was lost at 32 bytes: the packet picture differs from the triangle picture by 0.057 / 0.040 RMSE either way.
- The renderer reads the 32-byte buffer directly (`decode.hlsli`): 1.29 / 1.02 ms at 1280 by 800 and 1.65 / 1.19 ms at 1080p, the same
  as with 176 bytes to within 0.01 ms, over two alternating runs of each. Smaller packets did not make drawing faster, because the time is in the per-pixel
  search, which works on its own short-lived copy.
- Most of the saving is waste in the old layout: phase, tint and the second size carry nothing on this scene, the tangent can be rebuilt
  from the normal because both sizes are equal, and 17,517 uv rectangles serve all 347,305 packets.
- Packets remain larger than the triangles they stand for: 2.4 times in memory and 4 to 6 times on disk, coded the same way (sorted,
  differenced, deflated). The case for them is not storage of a mesh.
- Limits: one scene, whose packets are round and carry no curvature or wave phase; elongated packets need about 2 more bytes and curved ones more. The
  sizes other than 32 bytes were scored by decoding back to floats, not on the GPU. Colour compared on two views, direct light only.
