"""Alle Orte der Watchlist ohne Oberfläche aktualisieren.

  .venv/bin/python aktualisieren.py            # kurzfristig + langzeit
  .venv/bin/python aktualisieren.py kurz       # nur kurzfristig
  .venv/bin/python aktualisieren.py lang       # nur langzeit
"""
import sys

from atom import lauf, watchlist

was = sys.argv[1] if len(sys.argv) > 1 else "alles"
for ort in watchlist.lade_orte():
    if was in ("alles", "kurz"):
        e = lauf.kurzfristig(ort)
        print(f"{ort['name']}: kurzfristig {len(e['df'])} Monate", flush=True)
    if was in ("alles", "lang"):
        e = lauf.langzeit(ort)
        print(f"{ort['name']}: langzeit {len(e['df'])} Jahre", flush=True)
