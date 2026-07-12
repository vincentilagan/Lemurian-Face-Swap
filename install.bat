@echo off
REM ============================================================
REM  Lemurian 2.0 Studio - one-click installer
REM  Author: Vincent Ilagan
REM ============================================================
setlocal
cd /d "%~dp0"

echo.
echo  Lemurian 2.0 Studio - installer
echo  --------------------------------
echo.

REM --- find Python ---
where python >nul 2>nul
if errorlevel 1 (
  echo ERROR: Python not found. Install Python 3.10+ from https://python.org
  echo Make sure to tick "Add Python to PATH" during install.
  pause
  exit /b 1
)

REM --- create a local virtual environment ---
if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment (.venv)...
  python -m venv .venv
  if errorlevel 1 goto :err
)

set PY=.venv\Scripts\python.exe

echo Upgrading pip...
"%PY%" -m pip install --upgrade pip

echo.
echo Installing dependencies from requirements.txt...
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 goto :err

echo.
echo Optional: for NVIDIA GPU acceleration you can also run:
echo   "%PY%" -m pip uninstall -y onnxruntime ^&^& "%PY%" -m pip install onnxruntime-gpu
echo.

echo ============================================================
echo  DONE. To start the app, run:  run_windows.bat
echo.
echo  NOTE: place the face swapper model at:
echo    models\insightface\models\inswapper_128\inswapper_128.onnx
echo  (buffalo_l detector downloads automatically on first run)
echo ============================================================
echo.
pause
exit /b 0

:err
echo.
echo Installation failed. Read the error above.
pause
exit /b 1
