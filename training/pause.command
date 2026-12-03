#!/bin/zsh
# Doppelklick: Training speichern und anhalten. Danach kann der Mac auch ganz ausgeschaltet werden.
cd "$(dirname "$0")/.."
mkdir -p daten/training/laeufe; touch daten/training/laeufe/STOPP
echo "Speichere Zwischenstand ..."
while pgrep -f "training/(landbedeckung_training|neubau_training|tank_yolo|tank_maskrcnn|kern_vergleich)" >/dev/null; do sleep 3; done
echo "Angehalten. Weiter geht es mit weiter.command."
