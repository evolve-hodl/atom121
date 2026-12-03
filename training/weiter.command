#!/bin/zsh
# Doppelklick: Training starten oder nach einer Pause fortsetzen. Fertige Teile werden übersprungen.
cd "$(dirname "$0")/.."
P=.venv/bin/python; L=daten/training/laeufe; mkdir -p $L modelle
if pgrep -f "training/weiter_lauf.sh" >/dev/null; then echo "Das Training läuft schon."; exit 0; fi
rm -f $L/STOPP
nohup training/weiter_lauf.sh >> /tmp/training.log 2>&1 &
echo "Training läuft im Hintergrund. Pause: pause.command. Dieses Fenster kannst du schließen."
