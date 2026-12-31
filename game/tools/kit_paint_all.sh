#!/bin/bash
# kit_paint_all.sh root: paints every sheet that has no painting yet, about 4 minutes each. Needs ComfyUI on port 8189 (the graphics card); start it with --reserve-vram 5.
T="$(cd "$(dirname "$0")" && pwd -W 2>/dev/null || pwd)"; cd "${1:?root folder}"
for n in doorway faces bands piers round roof low short small; do [ -s sheet-$n.png ] || python -u "$T/kit_paint.py" paint . style.png $n 1 20; done
for n in wheel gears props; do [ -s sheet-$n.png ] || python -u "$T/kit_paint.py" paint . style-metal.png $n 1 20; done
