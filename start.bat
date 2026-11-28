@echo off
setlocal
title BalloonsTranslator
cd /d "%~dp0"

set PYTHONIOENCODING=utf-8
set PYTHONUNBUFFERED=1

echo ===================================================
echo   BalloonsTranslator
echo ===================================================
echo.

:: 1. Auto-detect or Auto-create Python Virtual Environment (venv)
if not exist "venv\Scripts\python.exe" (
    echo [!] Virtual environment .\venv not found.
    echo [*] Creating virtual environment [python -m venv venv]...
    python -m venv venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment. Please install Python 3.10-3.14.
        pause
        exit /b 1
    )
    echo [*] Installing requirements from requirements.txt...
    ".\venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto :setup_failed
)

:: 2. Launch BalloonsTranslator
set "BT_LAUNCH_MODE=--frozen"
if not exist "data\models\comictextdetector.pt" if not exist "data\models\comictextdetector.pt.onnx" set "BT_LAUNCH_MODE="
if not exist "data\models\lama_large_512px.ckpt" set "BT_LAUNCH_MODE="
echo [OK] Launching BalloonsTranslator GUI...
".\venv\Scripts\python.exe" launch.py %BT_LAUNCH_MODE% %*
set "BT_EXIT_CODE=%ERRORLEVEL%"

echo.
echo ===================================================
echo   BalloonsTranslator has closed.
echo ===================================================
pause
exit /b %BT_EXIT_CODE%

:setup_failed
echo [ERROR] Dependency installation failed. Activate the virtual environment and retry pip install -r requirements.txt.
pause
exit /b 1
