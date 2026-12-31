#!/bin/bash
# kit_plain.sh root piece ...: plain stone, bronze and wood colours for pieces that wait for their painting, so they can already be placed. Processor only.
T="$(cd "$(dirname "$0")" && pwd -W 2>/dev/null || pwd)"; K=${1:?root folder}; shift; PY=/z/Work/direct3d-env/venv/Scripts/python.exe; B="/c/Program Files/Blender Foundation/Blender 4.3/blender.exe"; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
one() { local P=${1:?piece}; "$PY" "$T/project_paint.py" "$K/$P" 1024 2>&1 | tr -d '\r' | grep "Error"; "$B" -b "$K/$P/god-uv.blend" -P "$T/painted_glb.py" -- "$K/$P" "$K/$P/painted.glb" --nolook 2>&1 | grep "Error"; echo plain > "$K/$P/paint.txt"
  if [ -f "$K/$P/level-2.ply" ]; then "$B" -b -P "$T/bake_skin.py" -- "$K/$P" 2>&1 | grep "Error\|line "; fi; echo "$P plain"; }
n=0; for p in "$@"; do one $p & n=$((n+1)); [ $((n % ${JOBS:-4})) = 0 ] && wait; done; wait
