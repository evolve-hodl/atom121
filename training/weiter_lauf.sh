#!/bin/zsh
# Alle Modelle nacheinander (eine Grafikeinheit). Jeder fertige Schritt hinterlässt eine Marke, damit er nicht doppelt läuft.
cd "$(dirname "$0")/.."
P=.venv/bin/python; L=daten/training/laeufe
schritt() {
  local name=$1; shift
  [ -e $L/fertig_$name ] && return
  [ -e $L/STOPP ] && { echo "== PAUSE"; exit; }
  echo "== $name"
  caffeinate -i $P -u "$@" && touch $L/fertig_$name || { [ -e $L/STOPP ] && echo "== PAUSE" || echo "== FEHLER bei $name"; exit; }
}
while pgrep -f "training/landbedeckung_daten.py" >/dev/null; do sleep 10; done
schritt landbedeckung_sentinel2_v2 training/landbedeckung_training.py sentinel2 3500
schritt landbedeckung_landsat training/landbedeckung_training.py landsat 6000
# Öltanks zurückgestellt (02.12.2026). Zum Fortsetzen die Rauten entfernen.
# schritt yolo training/tank_yolo.py
# schritt maskrcnn training/tank_maskrcnn.py 4000
# schritt tankmessung training/tank_messen.py
# Vergleich der Grundmodelle für den universellen Kern, eigene Python-Umgebung
P=.venv-train/bin/python
for m in unet prithvi_tiny terramind_tiny terramind_small; do schritt kern_$m training/kern_vergleich.py $m; done
echo "== FERTIG"
