@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" goto :bootstrap
".venv\Scripts\python.exe" -c "import PySide6, pyinaturalist, cv2, PIL, numpy, requests" >nul 2>nul
if errorlevel 1 goto :bootstrap

".venv\Scripts\python.exe" app.py %*
goto :eof

:bootstrap
where py >nul 2>nul
if %errorlevel%==0 (
  py -3 bootstrap.py %*
) else (
  python bootstrap.py %*
)
