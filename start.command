#!/bin/zsh
# Doppelklick im Finder startet die App im Browser.
cd "$(dirname "$0")"
if lsof -nP -iTCP:8521 -sTCP:LISTEN >/dev/null 2>&1; then
  echo "atom121 läuft schon, öffne Browser."
  open http://localhost:8521
  exit 0
fi
if [ ! -d .venv ]; then
  /opt/homebrew/bin/python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
fi
(sleep 3; open http://localhost:8521) &
.venv/bin/streamlit run app.py --server.headless true --browser.gatherUsageStats false
