#!/usr/bin/env bash
set -e

echo "============================================================"
echo "  CuraAI - Intelligent Healthcare AI Agent Setup (Unix)"
echo "============================================================"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if ! command -v python3 >/dev/null 2>&1; then
  echo "[ERROR] python3 is required (3.10+)."
  exit 1
fi

if ! command -v npm >/dev/null 2>&1; then
  echo "[ERROR] Node.js and npm are required (18+)."
  exit 1
fi

if [ ! -f ".env" ] && [ -f ".env.example" ]; then
  cp ".env.example" ".env"
  echo "[OK] Created .env from .env.example"
fi

echo "[1/2] Creating Python virtual environment and installing backend packages..."
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
deactivate
cd ..

echo "[2/2] Installing frontend dependencies..."
cd frontend
npm install
cd ..

echo ""
echo "Setup completed! Run ./start.sh to launch CuraAI."
