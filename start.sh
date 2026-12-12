#!/usr/bin/env bash
# PriceLab one-command start (macOS / Linux / Git Bash).
#   1. create .venv with Python 3.12 if it is missing   2. install the pinned Python packages when they change
#   3. build the frontend if needed                     4. serve everything at http://localhost:8000 and open it
# Use "./start.sh --rebuild" to force a fresh frontend build; set PRICELAB_PORT to use another port.
# Works with the bash 3.2 that macOS ships.
set -euo pipefail
cd "$(dirname "$0")"

PORT="${PRICELAB_PORT:-8000}"

say() { echo "[PriceLab] $*"; }
is_py312() { "$@" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))' >/dev/null 2>&1; }
has_pip() { "$1" -m pip --version >/dev/null 2>&1 || "$1" -m ensurepip -q >/dev/null 2>&1; }
venv_python() {
  if [[ -x .venv/Scripts/python.exe ]]; then echo .venv/Scripts/python.exe   # Git Bash on Windows
  elif [[ -x .venv/bin/python ]]; then echo .venv/bin/python
  fi
}
node_ok() {  # Vite needs Node 20.19+ or 22.12+
  node -e 'const [a, b] = process.versions.node.split(".").map(Number);
           process.exit(a > 22 || (a === 22 && b >= 12) || (a === 20 && b >= 19) ? 0 : 1)' >/dev/null 2>&1
}

# ---------------------------------------------------------------- Python 3.12 virtual environment
PY="$(venv_python)"
if [[ -n "$PY" ]] && ! { is_py312 "$PY" && has_pip "$PY"; }; then
  say "The existing .venv is not a working Python 3.12 environment; recreating it..."
  rm -rf .venv
  PY=""
fi

if [[ -z "$PY" ]]; then
  say "Creating the Python virtual environment (Python 3.12)..."
  created=no
  for candidate in python3.12 python3 python; do
    if command -v "$candidate" >/dev/null 2>&1 && is_py312 "$candidate"; then
      "$candidate" -m venv .venv >/dev/null 2>&1 || true
      created=yes
      break
    fi
  done
  if [[ $created == no ]] && command -v py >/dev/null 2>&1 && is_py312 py -3.12; then
    py -3.12 -m venv .venv >/dev/null 2>&1 || true   # the Windows Python launcher (Git Bash)
    created=yes
  fi
  if [[ $created == no ]] && command -v uv >/dev/null 2>&1; then
    say "No Python 3.12 on this computer; uv is fetching one..."
    uv venv --quiet --seed --python 3.12 .venv || true
  fi
  PY="$(venv_python)"
  if [[ -z "$PY" ]] || ! is_py312 "$PY" || ! has_pip "$PY"; then
    rm -rf .venv   # never leave a half-made environment behind: the next run would trip over it
    say "PriceLab needs Python 3.12 with its venv module. Install it, then run ./start.sh again:"
    say "  macOS:          brew install python@3.12"
    say "  Ubuntu/Debian:  sudo apt install python3.12 python3.12-venv"
    say "                  (on Ubuntu releases without python3.12, use the deadsnakes PPA or uv)"
    say "  any system:     install uv (https://docs.astral.sh/uv/); this script then fetches Python 3.12 itself"
    exit 1
  fi
fi

if ! cmp -s backend/requirements.txt .venv/requirements.stamp; then
  say "Installing Python packages, this takes a few minutes the first time..."
  "$PY" -m pip install --disable-pip-version-check -q -r backend/requirements.txt
  cp backend/requirements.txt .venv/requirements.stamp
fi

# ---------------------------------------------------------------- frontend
if [[ "${1:-}" == "--rebuild" || ! -f frontend/dist/index.html ]]; then
  if ! command -v npm >/dev/null 2>&1 || ! node_ok; then
    say "Node.js 20.19+ or 22.12+ is needed to build the frontend: https://nodejs.org"
    exit 1
  fi
  say "Building the frontend..."
  (cd frontend && { cmp -s package-lock.json node_modules/.lock-stamp || { npm ci --no-audit --no-fund && cp package-lock.json node_modules/.lock-stamp; }; } && npm run build)
fi

# ---------------------------------------------------------------- serve
say "Starting at http://localhost:$PORT  (press Ctrl+C to stop)"
cd backend
exec "../$PY" -m pricelab --open --port "$PORT"
