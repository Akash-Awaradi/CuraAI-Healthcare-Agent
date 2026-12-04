#!/usr/bin/env bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ ! -f "backend/.venv/bin/python" ]; then
  echo "[ERROR] Backend virtual environment not found. Run ./setup.sh first."
  exit 1
fi

cleanup() {
  echo ""
  echo "Stopping CuraAI servers..."
  kill "$BACKEND_PID" "$FRONTEND_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

echo "Starting FastAPI backend on http://127.0.0.1:8000 ..."
(
  cd backend
  source .venv/bin/activate
  uvicorn app:app --host 127.0.0.1 --port 8000 --reload
) &
BACKEND_PID=$!

echo "Starting React + Vite frontend on http://localhost:5173 ..."
(
  cd frontend
  npm run dev
) &
FRONTEND_PID=$!

sleep 3
if command -v xdg-open >/dev/null 2>&1; then
  xdg-open http://localhost:5173 >/dev/null 2>&1 || true
elif command -v open >/dev/null 2>&1; then
  open http://localhost:5173 >/dev/null 2>&1 || true
fi

echo "CuraAI is running at http://localhost:5173 (Ctrl+C to stop)"
wait
