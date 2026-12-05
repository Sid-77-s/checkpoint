# Magic Mirror Full-Stack PowerShell Launcher
Set-Location -Path $PSScriptRoot
$env:PYTHONPATH = ".;MagicMirror_Visualisation;magic_mirror_nlp/nlp/sandbox;magic_mirror_nlp/nlp"

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  Magic Mirror - Full-Stack Multimodal Visualization" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

$pythonExe = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $pythonExe)) {
    Write-Host "Error: Virtual environment Python not found at '$pythonExe'." -ForegroundColor Red
    Write-Host "Create the .venv virtual environment and install dependencies before running this launcher." -ForegroundColor Yellow
    exit 1
}

$distIndex = Join-Path $PSScriptRoot "frontend\dist\index.html"
$needsBuild = -not (Test-Path -LiteralPath $distIndex)
if (-not $needsBuild) {
    $distTime = (Get-Item -LiteralPath $distIndex).LastWriteTimeUtc
    $watchFiles = @(
        "frontend\index.html",
        "frontend\package.json",
        "frontend\scripts\sync-assets.mjs",
        "frontend\tsconfig.json",
        "frontend\vite.config.ts",
        "assets\manifest.json"
    )
    foreach ($relPath in $watchFiles) {
        $fullPath = Join-Path $PSScriptRoot $relPath
        if ((Test-Path -LiteralPath $fullPath) -and ((Get-Item -LiteralPath $fullPath).LastWriteTimeUtc -gt $distTime)) {
            $needsBuild = $true
            break
        }
    }
    if (-not $needsBuild) {
        $srcDir = Join-Path $PSScriptRoot "frontend\src"
        if (Test-Path -LiteralPath $srcDir) {
            $newerSrc = Get-ChildItem -LiteralPath $srcDir -Recurse -File | Where-Object { $_.LastWriteTimeUtc -gt $distTime } | Select-Object -First 1
            if ($newerSrc) {
                $needsBuild = $true
            }
        }
    }
}

if ($needsBuild) {
    Write-Host "Building frontend bundle (frontend/dist)..." -ForegroundColor Yellow
    Push-Location (Join-Path $PSScriptRoot "frontend")
    try {
        & npm run build
        if ($LASTEXITCODE -ne 0) {
            Write-Host "Frontend build failed with exit code $LASTEXITCODE." -ForegroundColor Red
            exit $LASTEXITCODE
        }
    } finally {
        Pop-Location
    }
}

Write-Host "Starting Magic Mirror backend & web UI (http://127.0.0.1:8765)..." -ForegroundColor Yellow
& $pythonExe mirror_server.py @args
exit $LASTEXITCODE
