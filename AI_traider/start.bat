@echo off
echo.
echo ==========================================
echo      AI Trading Simulator
echo ==========================================
echo.

cd /d "%~dp0"

if not exist ".venv\Scripts\activate.bat" (
    echo [1/3] Creating virtual environment...
    python -m venv .venv
    if errorlevel 1 (
        echo ERROR: python not found. Install Python 3.9+
        pause
        exit /b 1
    )
)

echo [2/3] Installing dependencies...
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: pip install failed
    pause
    exit /b 1
)

echo.
echo [3/3] Starting server...
echo.
echo  Open browser: http://localhost:8000
echo  Press Ctrl+C to stop
echo.
python main.py
pause
