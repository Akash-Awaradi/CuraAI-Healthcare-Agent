@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo   Starting CuraAI - Intelligent Healthcare AI Agent
echo ============================================================

if not exist "backend\.venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found. Please run setup.bat first.
    pause
    exit /b 1
)

if not exist "frontend\node_modules" (
    echo [ERROR] Frontend node_modules not found. Please run setup.bat first.
    pause
    exit /b 1
)

echo Starting Python FastAPI backend on http://127.0.0.1:8000 ...
start "CuraAI Backend (FastAPI)" cmd /k "cd /d "%~dp0backend" && .venv\Scripts\activate.bat && uvicorn app:app --host 127.0.0.1 --port 8000 --reload"

echo Starting React + Vite frontend on http://localhost:5173 ...
start "CuraAI Frontend (Vite)" cmd /k "cd /d "%~dp0frontend" && npm.cmd run dev"

timeout /t 4 /nobreak >nul
echo Opening CuraAI in your default browser...
start http://localhost:5173

echo.
echo CuraAI is running!
echo   Frontend: http://localhost:5173
echo   Backend API: http://127.0.0.1:8000/docs
echo.
