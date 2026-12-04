#!/usr/bin/env bash
# Start the IRAP API (port 8000) and the dashboard dev server (port 5173).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
PY="${IRAP_PYTHON:-$HOME/.venvs/irap/bin/python}"
cd "$ROOT/backend" && "$PY" -m irap.cli serve --port 8000 &
API=$!
trap 'kill $API 2>/dev/null' EXIT
cd "$ROOT/frontend" && npx vite --port 5173 --host 127.0.0.1
