#!/bin/zsh
# All models one after another (one GPU). Every finished step leaves a mark, so that it does not run twice.
cd "$(dirname "$0")/.."
P=.venv/bin/python; L=data/training/runs
step() {
  local name=$1; shift
  [ -e $L/done_$name ] && return
  [ -e $L/STOP ] && { echo "== PAUSE"; exit; }
  echo "== $name"
  caffeinate -i $P -u "$@" && touch $L/done_$name || { [ -e $L/STOP ] && echo "== PAUSE" || echo "== ERROR in $name"; exit; }
}
while pgrep -f "training/land_cover_data.py" >/dev/null; do sleep 10; done
step land_cover_sentinel2_v2 training/land_cover_training.py sentinel2 3500
step land_cover_landsat training/land_cover_training.py landsat 6000
# Oil tanks are on hold. Remove the hash signs to continue.
# step yolo training/tank_yolo.py
# step maskrcnn training/tank_maskrcnn.py 4000
# step tank_evaluate training/tank_evaluate.py
# Comparison of foundation models for the universal backbone, separate Python environment
P=.venv-train/bin/python
for m in unet prithvi_tiny terramind_tiny terramind_small; do step backbone_$m training/backbone_comparison.py $m; done
echo "== DONE"
