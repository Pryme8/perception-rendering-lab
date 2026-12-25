# Brief: shapes that morph while they draw and collide (support maps)

For the second agent (Neon). Owner approved pursuing this on 2026-12-25. Work in `wild/` only, in the working tree on `main`; do not commit
or push. Hand off through `.comms/to-orchestrator.md`; the orchestrator re-runs and merges. This is avenue 3b; 3a (deforming packets) waits
until this one is measured.

## The question

Is there a workload where a support map does something a triangle mesh has to pay for? Candidate: a convex solid that changes shape
continuously. The support map of a blend, S(d) = (1 - t) S_A(d) + t S_B(d), is the support map of the Minkowski blend of A and B, so the
drawn shape and the collider change together with no re-meshing. That identity is textbook; do not claim it. The claim to test is cost and
agreement against the triangle route.

## Build

1. In the GPU physics path (`wild/gpu-physics.js` and its page), bodies whose shape is a blend of two existing support maps with a
   per-body t that changes every frame (start with a sine per body, phases spread). Drawing and the GJK/EPA narrow phase both evaluate
   the blended map. Keep the unblended path untouched when no body morphs.
2. A triangle reference for the same scene: each frame, each morphing body is re-meshed by sampling the same blended map on a fixed
   direction set (say 162 and 642 directions), with normals, drawn as triangles; its collider is the convex hull of those points, tested
   with the same GJK on the point set (support = max over vertices). Do the re-mesh on the GPU if it is quick to write, otherwise on the
   CPU, and say which. This is the fair opponent: same shapes, same solver, mesh instead of function.
3. Also state the cheap triangle route honestly: two meshes with matching vertices can be blended in a vertex shader for drawing at no
   re-mesh cost. Then only the collider differs. Measure that variant too if it takes under an hour.

## Measure and report

- GPU ms per frame at 1280 by 800 for 256 and 1,024 morphing bodies: physics, draw, total, for support maps and for each triangle route
  (plus CPU ms where the route uses the CPU). Timestamps are quantised to 0.1 ms: average 40 frames.
- Agreement: for a few thousand random body pairs at random t, contact or not and penetration depth from the blended map against the
  642-direction hull. Report disagreements and the largest depth difference in units of body size.
- Drawn shape against collider: the existing depth-agreement check, on morphing bodies.
- Stability: does a pile of morphing bodies settle, jitter or explode; NaN and out-of-bounds counts over 600 frames.
- What broke, and where triangles simply win.

## Limits

No downloads, no new agents, no new server (port 8123). Under about 300k tokens. One-page hand-off. Before measuring, reload the scene
with animation off where a fixed pose matters. Prior work to name and not re-claim: support functions and Minkowski sums (textbook; Gilbert,
Johnson and Keerthi 1988; van den Bergen 2003), sphere-swept and blended convex primitives in physics engines. One search for "morphing
convex shapes via support function blending" is enough; report what it finds.
