"""Refresh all watchlist locations without the user interface.

  .venv/bin/python refresh.py          # short term + long term
  .venv/bin/python refresh.py short    # short term only
  .venv/bin/python refresh.py long     # long term only
"""
import sys

from atom import pipeline, watchlist

what = sys.argv[1] if len(sys.argv) > 1 else "everything"
for place in watchlist.load_places():
    if what in ("everything", "short"):
        e = pipeline.short_term(place)
        print(f"{place['name']}: short term, {len(e['df'])} months", flush=True)
    if what in ("everything", "long"):
        e = pipeline.long_term(place)
        print(f"{place['name']}: long term, {len(e['df'])} years", flush=True)
