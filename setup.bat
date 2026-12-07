@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" python -m venv .venv
".venv\Scripts\python.exe" -m pip install --cache-dir ".cache\pip" -r requirements.txt
if errorlevel 1 (
  echo Installation failed. Check the output above.
) else (
  echo Ready. Run start.bat to open the app.
)
pause
