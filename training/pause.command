#!/bin/zsh
# Double-click: save and stop the training. Afterwards the Mac can be switched off completely.
cd "$(dirname "$0")/.."
mkdir -p data/training/runs; touch data/training/runs/STOP
echo "Saving checkpoint ..."
while pgrep -f "training/(land_cover_training|new_construction_training|tank_yolo|tank_maskrcnn|backbone_comparison)" >/dev/null; do sleep 3; done
echo "Stopped. Continue with resume.command."
