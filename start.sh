#!/usr/bin/env bash
# PriceLab one-command start (macOS / Linux / Git Bash).
#   1. create .venv if it is missing      2. install the pinned Python packages when they change
#   3. build the frontend if needed       4. serve everything at http://localhost:8000 and open it
# Use "./start.sh --rebuild" to force a fresh frontend build.
set -euo pipefail
cd "$(dirname "$0")"

if [[ -x .venv/Scripts/python.exe ]]; then PY=.venv/Scripts/python.exe   # Git Bash on Windows
elif [[ -x .venv/bin/python ]]; then PY=.venv/bin/python
else
  echo "[PriceLab] Creating the Python virtual environment..."
  python3.12 -m venv .venv 2>/dev/null || python3 -m venv .venv || python -m venv .venv
  if [[ -x .venv/Scripts/python.exe ]]; then PY=.venv/Scripts/python.exe; else PY=.venv/bin/python; fi
fi

if ! cmp -s backend/requirements.txt .venv/requirements.stamp; then
  echo "[PriceLab] Installing Python packages, this takes a few minutes the first time..."
  "$PY" -m pip --version >/dev/null 2>&1 || "$PY" -m ensurepip -q
  "$PY" -m pip install --disable-pip-version-check -q -r backend/requirements.txt
  cp backend/requirements.txt .venv/requirements.stamp
fi

if [[ "${1:-}" == "--rebuild" || ! -f frontend/dist/index.html ]]; then
  command -v npm >/dev/null || { echo "[PriceLab] Node.js is needed to build the frontend: https://nodejs.org"; exit 1; }
  echo "[PriceLab] Building the frontend..."
  (cd frontend && { cmp -s package-lock.json node_modules/.lock-stamp || { npm ci --no-audit --no-fund && cp package-lock.json node_modules/.lock-stamp; }; } && npm run build)
fi

echo "[PriceLab] Starting at http://localhost:8000  (press Ctrl+C to stop)"
cd backend
exec "../$PY" -m pricelab --open
