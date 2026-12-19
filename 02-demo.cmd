@echo off
setlocal
cd /d "%~dp0"
set "PROJECT_AUTONOMY_TARGET_STATIONARY=1"
if not exist ".venv\Scripts\python.exe" (
    echo Run 01-install.cmd first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -m algorithm_v19.viewer --model checkpoints/step_000794624 --level 6 --random --layers live camera %*
if errorlevel 1 pause
