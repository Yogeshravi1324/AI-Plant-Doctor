@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" scripts\plant_doctor_launcher.py status %*
pause
