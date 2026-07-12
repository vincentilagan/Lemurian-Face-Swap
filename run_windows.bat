@echo off
setlocal
cd /d "%~dp0"
echo Starting Lemurian 2.0 Studio
echo Folder: %CD%
echo.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_windows.ps1"
echo.
echo Lemurian 2.0 stopped or failed. Read any error above.
echo.
pause
