@echo off
setlocal
title Magic Mirror - Full-Stack Multimodal Visualization System
cd /d "%~dp0"
echo ============================================================
echo   Magic Mirror - Full-Stack Multimodal Visualization
echo ============================================================
echo.

set "PYTHONPATH=.;MagicMirror_Visualisation;magic_mirror_nlp/nlp/sandbox;magic_mirror_nlp/nlp"
set "PYTHON_EXE=.venv\Scripts\python.exe"

if not exist "%PYTHON_EXE%" (
    echo [ERROR] Virtual environment Python not found at "%CD%\%PYTHON_EXE%".
    echo Create the .venv virtual environment and install dependencies before running this launcher.
    pause
    exit /b 1
)

set "NEED_BUILD=0"
if not exist "frontend\dist\index.html" set "NEED_BUILD=1"

if "%NEED_BUILD%"=="0" (
    powershell -NoProfile -ExecutionPolicy Bypass -Command "$d=(Get-Item -LiteralPath 'frontend\dist\index.html').LastWriteTimeUtc; $paths=@('frontend\index.html','frontend\package.json','frontend\scripts\sync-assets.mjs','frontend\tsconfig.json','frontend\vite.config.ts','assets\manifest.json'); $stale=$false; foreach($p in $paths){ if((Test-Path -LiteralPath $p) -and ((Get-Item -LiteralPath $p).LastWriteTimeUtc -gt $d)){ $stale=$true; break } }; if(-not $stale -and (Test-Path -LiteralPath 'frontend\src')){ if(Get-ChildItem -LiteralPath 'frontend\src' -Recurse -File | Where-Object { $_.LastWriteTimeUtc -gt $d } | Select-Object -First 1){ $stale=$true } }; if($stale){ exit 2 } else { exit 0 }" >nul 2>nul
    if errorlevel 1 set "NEED_BUILD=1"
)

if "%NEED_BUILD%"=="1" goto :build_frontend
goto :start_server

:build_frontend
echo Building frontend bundle...
pushd frontend
call npm run build
set "BUILD_EXIT=%ERRORLEVEL%"
popd
if not "%BUILD_EXIT%"=="0" (
    echo Frontend build failed with code %BUILD_EXIT%.
    pause
    exit /b %BUILD_EXIT%
)

:start_server
echo Starting Magic Mirror backend and web UI (http://127.0.0.1:8765)...
"%PYTHON_EXE%" mirror_server.py %*
set "RUN_EXIT=%ERRORLEVEL%"
if not "%RUN_EXIT%"=="0" (
    echo.
    echo System exited with code %RUN_EXIT%.
    pause
    exit /b %RUN_EXIT%
)
exit /b 0
