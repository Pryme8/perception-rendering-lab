#!/bin/bash
# kit_quilt.sh root piece ...: paints all-stone pieces with stones cut from the painted ones (quilt.py), projects that and rebuilds the detail levels. Processor only.
T="$(cd "$(dirname "$0")" && pwd -W 2>/dev/null || pwd)"; K=${1:?root folder}; shift; PY=/z/Work/direct3d-env/venv/Scripts/python.exe; B="/c/Program Files/Blender Foundation/Blender 4.3/blender.exe"; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
"$PY" "$T/quilt.py" "$K" "$@" | tr -d '\r'
one() { local P=${1:?piece}; cd "$K/$P"; v=(); for f in turn-*.json; do x=${f#turn-}; x=${x%.json}; v+=("$x=pic-$x.png"); done
  EXACT=1 PICS=1024 "$PY" "$T/project_paint.py" . $(case $P in *wide*) echo 1536;; *) echo 1024;; esac) "${v[@]}" 2>&1 | tr -d '\r' | grep "Error\|painted from" | sed "s/^/$P /"; "$B" -b god-uv.blend -P "$T/painted_glb.py" -- "$K/$P" "$K/$P/painted.glb" --nolook 2>&1 | grep "Error"; echo quilted > paint.txt
  if [ -f level-2.ply ]; then "$B" -b -P "$T/bake_skin.py" -- "$K/$P" 2>&1 | grep "Error\|line "; fi; echo "$P done"; }
n=0; for p in "$@"; do one $p & n=$((n+1)); [ $((n % ${JOBS:-5})) = 0 ] && wait; done; wait
