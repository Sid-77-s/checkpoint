@echo off
title Magic Mirror — Full-Stack Multimodal Visualization System
cd /d "%~dp0"
echo ============================================================
echo   Magic Mirror - Full-Stack Multimodal Visualization
echo ============================================================
echo.

set PYTHONPATH=.;MagicMirror_Visualisation;magic_mirror_nlp/nlp/sandbox;magic_mirror_nlp/nlp

if not exist "frontend\dist\index.html" (
    echo Building frontend bundle...
    pushd frontend
    call npm run build
    if %ERRORLEVEL% NEQ 0 (
        popd
        echo Frontend build failed with code %ERRORLEVEL%.
        pause
        exit /b %ERRORLEVEL%
    )
    popd
)

echo Starting Magic Mirror backend and web UI (http://127.0.0.1:8765)...
.venv\Scripts\python.exe mirror_server.py %*
if %ERRORLEVEL% NEQ 0 (
    echo.
    echo System exited with code %ERRORLEVEL%.
    pause
)
