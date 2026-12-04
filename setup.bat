@echo off
setlocal enabledelayedexpansion
echo ============================================================
echo   CuraAI - Intelligent Healthcare AI Agent Setup (Windows)
echo ============================================================
echo.

cd /d "%~dp0"

where python >nul 2>nul
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Python is not installed or not in PATH.
    echo Please install Python 3.10+ from https://www.python.org/downloads/
    pause
    exit /b 1
)

where node >nul 2>nul
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Node.js is not installed or not in PATH.
    echo Please install Node.js 18+ from https://nodejs.org/
    pause
    exit /b 1
)

if not exist ".env" (
    if exist ".env.example" (
        copy ".env.example" ".env" >nul
        echo [OK] Created .env from .env.example
    )
)

echo.
echo [1/3] Setting up Python virtual environment in backend\.venv...
cd backend
if not exist ".venv" (
    python -m venv .venv
    if %ERRORLEVEL% neq 0 (
        echo [ERROR] Failed to create Python virtual environment.
        pause
        exit /b 1
    )
)

call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Failed to install backend Python dependencies.
    pause
    exit /b 1
)
cd ..

echo.
echo [2/3] Installing React frontend dependencies...
cd frontend
call npm.cmd install
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Failed to install frontend npm dependencies.
    pause
    exit /b 1
)
cd ..

echo.
echo [3/3] Setup completed successfully!
echo.
echo Next steps:
echo   1. Run start.bat to launch CuraAI.
echo   2. Open Settings in CuraAI (or edit .env) to configure your Gemini API key or Ollama model.
echo.
pause
