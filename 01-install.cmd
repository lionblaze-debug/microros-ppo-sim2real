@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3.11 -m venv .venv
    if errorlevel 1 goto fail
)
".venv\Scripts\python.exe" -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m pip install -r requirements-demo.txt
if errorlevel 1 goto fail
echo Setup complete. Run 02-demo.cmd or 03-camera-demo.cmd.
pause
exit /b 0
:fail
echo Setup failed. Install 64-bit Python 3.11 and check network access, then retry.
pause
exit /b 1
