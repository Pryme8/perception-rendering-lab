#!/bin/bash
# kit_project.sh root sheet [sheet ...]: cuts painted sheets and projects them; writes root/<piece>/painted.glb
T="$(cd "$(dirname "$0")" && pwd -W 2>/dev/null || pwd)"; K=$1; shift; PY=/z/Work/direct3d-env/venv/Scripts/python.exe; B="/c/Program Files/Blender Foundation/Blender 4.3/blender.exe"
"$PY" "$T/kit_paint.py" cut "$K" "$@" | tr -d '\r'
one() { cd "$K/$1"; v=(); for f in pic-*.png; do x=${f#pic-}; x=${x%.png}; v+=("$x=pic-$x.png"); done
  PICS=${PICS:-1024} "$PY" "$T/project_paint.py" . ${TEX:-1024} "${v[@]}" 2>&1 | tr -d '\r' | grep "edges agree\|Error\|painted from" | sed "s/^/$1 /"; "$B" -b god-uv.blend -P "$T/painted_glb.py" -- "$K/$1" "$K/$1/painted.glb" --nolook 2>&1 | grep "Error"; echo painted > paint.txt
  if [ -f level-2.ply ]; then "$B" -b -P "$T/bake_skin.py" -- "$K/$1" 2>&1 | grep "BAKED\|Error\|line "; fi; }      # the smaller detail levels, built by kit_levels.sh
n=0; for p in $("$PY" -c "import json,sys; S=json.load(open(sys.argv[1])); print(*dict.fromkeys(c[0] for s in sys.argv[2:] for c in S[s]['cells']))" "$T/kit_sheets.json" "$@" | tr -d '\r'); do one $p & n=$((n+1)); [ $((n % 5)) = 0 ] && wait; done; wait
