#!/bin/bash
# kit_levels.sh root piece [piece ...]: builds the detail levels of each piece; pieces that are already painted also get their paint moved over. Processor only.
T="$(cd "$(dirname "$0")" && pwd -W 2>/dev/null || pwd)"; K=${1:?root folder}; shift; PY=/z/Work/direct3d-env/venv/Scripts/python.exe; B="/c/Program Files/Blender Foundation/Blender 4.3/blender.exe"; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
one() { local P=${1:?piece}; "$PY" "$T/one_skin.py" fuse "$K/$P" 2>&1 | tr -d '\r'; "$B" -t 2 -b -P "$T/reduce_skin.py" -- "$K/$P" 2>&1 | grep "Error"; "$PY" "$T/one_skin.py" fit "$K/$P" 2>&1 | tr -d '\r'
  rm -f -- "${K:?}/${P:?}/skin-full.ply" "${K:?}/${P:?}/skin-plain.ply"      # the two big temporary files
  if [ -f "$K/$P/painted.glb" ]; then "$B" -b -P "$T/bake_skin.py" -- "$K/$P" 2>&1 | grep "BAKED\|Error\|line "; fi; }
n=0; for p in "$@"; do one $p & n=$((n+1)); [ $((n % ${JOBS:-4})) = 0 ] && wait; done; wait
