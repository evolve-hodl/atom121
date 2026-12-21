#!/bin/zsh
# Double-click in Finder starts the previous Streamlit interface in the browser.
cd "$(dirname "$0")"
if lsof -nP -iTCP:8521 -sTCP:LISTEN >/dev/null 2>&1; then
  echo "atom121 is already running, opening the browser."
  open http://localhost:8521
  exit 0
fi
if [ ! -d .venv ]; then
  /opt/homebrew/bin/python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
fi
(sleep 3; open http://localhost:8521) &
.venv/bin/streamlit run app.py --server.headless true --browser.gatherUsageStats false
