@echo off
chcp 65001 >nul
setlocal
title PiPER 短袖 T 恤叠衣仿真后台（关闭此窗口即停止仿真）
cd /d "%~dp0"
if not exist "assets\workstation\piper_master.usdc" (
    echo Rear arm asset missing. Follow README.md to run scripts\convert_master_arm.py first.
    goto fail
)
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
"%PY%" -B -m scripts.material_atlas
if errorlevel 1 goto fail
echo Starting PiPER T-shirt simulation console...
"%PY%" -m gateway --open --auto-start
if not errorlevel 1 exit /b 0
:fail
echo Console could not start. See the message above.
pause
exit /b 1
