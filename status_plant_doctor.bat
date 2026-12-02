@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo The project virtual environment is missing. See deploy\WINDOWS.md.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" scripts\plant_doctor_launcher.py status %*
set "result=%errorlevel%"
pause
exit /b %result%
