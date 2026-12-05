# Magic Mirror Full-Stack PowerShell Launcher
Set-Location -Path $PSScriptRoot
$env:PYTHONPATH = ".;MagicMirror_Visualisation;magic_mirror_nlp/nlp/sandbox;magic_mirror_nlp/nlp"

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  Magic Mirror - Full-Stack Multimodal Visualization" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

$distIndex = Join-Path $PSScriptRoot "frontend\dist\index.html"
$needsBuild = -not (Test-Path $distIndex)
if (-not $needsBuild) {
    $distTime = (Get-Item $distIndex).LastWriteTimeUtc
    $srcDir = Join-Path $PSScriptRoot "frontend\src"
    if (Test-Path $srcDir) {
        $newerSrc = Get-ChildItem -Path $srcDir -Recurse -File | Where-Object { $_.LastWriteTimeUtc -gt $distTime } | Select-Object -First 1
        if ($newerSrc) {
            $needsBuild = $true
        }
    }
    $rootHtml = Join-Path $PSScriptRoot "frontend\index.html"
    if ((Test-Path $rootHtml) -and ((Get-Item $rootHtml).LastWriteTimeUtc -gt $distTime)) {
        $needsBuild = $true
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
& "$PSScriptRoot\.venv\Scripts\python.exe" mirror_server.py @args
exit $LASTEXITCODE
