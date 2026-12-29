#!/usr/bin/env bash
# Gambit Bot-Exploit Trainer — launcher
# Activates the local virtualenv and starts the Flask server on http://localhost:5000
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [[ ! -x "venv/bin/python" ]]; then
  echo "error: virtualenv missing at $SCRIPT_DIR/venv" >&2
  echo "fix:   python3 -m venv venv && ./venv/bin/pip install flask treys" >&2
  exit 1
fi

# shellcheck disable=SC1091
source venv/bin/activate

echo "Starting Gambit Bot-Exploit Trainer on http://localhost:${PORT:-5000} (Ctrl+C to stop)"
exec python app.py
