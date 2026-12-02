@echo off
setlocal
cd /d "%~dp0"
set "PY=runtime\console-env\Scripts\python.exe"
if not exist "%PY%" (
    py -3 -m venv runtime\console-env
    if errorlevel 1 goto fail
)
"%PY%" -c "import fastapi, uvicorn, httpx, websockets, PIL, psutil, win32job, yaml, h5py, numpy" >nul 2>&1
if errorlevel 1 (
    "%PY%" -m pip install -r gateway\requirements.txt
    if errorlevel 1 goto fail
)
"%PY%" -m gateway --open
if not errorlevel 1 exit /b 0
:fail
echo Console could not start. See the message above.
pause
exit /b 1
