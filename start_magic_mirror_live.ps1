<#
.SYNOPSIS
    One-command live launcher for Magic Mirror (Local Python Backend + Cloudflare Tunnel + Cloudflare Pages).
.DESCRIPTION
    1. Verifies .venv\Scripts\python.exe, Ollama (http://127.0.0.1:11434), and cloudflared.exe.
    2. Builds frontend/dist (`npm --prefix frontend run build`) unless -SkipBuild is passed,
       BEFORE writing frontend/dist/runtime-config.json (vite emptyOutDir=true).
    3. Starts mirror_server.py and waits for http://127.0.0.1:$Port/api/health -> 200 JSON { ok: true }.
    4. Starts `cloudflared.exe tunnel --url http://127.0.0.1:$Port` with redirected log files and
       polls asynchronously until `https://<id>.trycloudflare.com` is parsed.
    5. Writes frontend/dist/runtime-config.json with `{ "backendUrl": "<tunnel-url>" }` (UTF-8 no BOM).
    6. Deploys frontend/dist to Cloudflare Pages (`magic-mirror-loadingg`, branch `main`) unless -SkipDeploy.
    7. Verifies `<tunnel-url>/api/health` returns 200 JSON, prints & opens the live URL unless -NoBrowser,
       and keeps both processes running until Ctrl+C / exit, terminating them cleanly in finally{}.
#>
[CmdletBinding()]
param(
    [int]$Port = 8765,
    [int]$Device = 0,
    [int]$MicDevice = 1,
    [string]$Backend = "auto",
    [string]$Model = "base.en",
    [string]$OllamaModel = "qwen2.5:3b",
    [switch]$SkipBuild,
    [switch]$SkipDeploy,
    [switch]$NoBrowser
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$RepoRoot = $PSScriptRoot
$FrontendDir = Join-Path $RepoRoot 'frontend'
$DistDir = Join-Path $FrontendDir 'dist'
$PythonExe = Join-Path $RepoRoot '.venv\Scripts\python.exe'
$ProjectName = 'magic-mirror-loadingg'
$BranchName = 'main'
$PagesBaseUrl = 'https://magic-mirror-loadingg.pages.dev'

function Write-Step {
    param([string]$Message)
    Write-Host "`n==> $Message" -ForegroundColor Cyan
}

function Resolve-CloudflaredPath {
    $cmd = Get-Command 'cloudflared.exe' -ErrorAction SilentlyContinue
    if ($cmd -and $cmd.Source -and (Test-Path -LiteralPath $cmd.Source -PathType Leaf)) {
        return $cmd.Source
    }
    $cmdNoExt = Get-Command 'cloudflared' -ErrorAction SilentlyContinue
    if ($cmdNoExt -and $cmdNoExt.Source -and (Test-Path -LiteralPath $cmdNoExt.Source -PathType Leaf)) {
        return $cmdNoExt.Source
    }
    $wingetFallback = 'C:\Users\HP\AppData\Local\Microsoft\WinGet\Packages\Cloudflare.cloudflared_Microsoft.Winget.Source_8wekyb3d8bbwe\cloudflared.exe'
    if (Test-Path -LiteralPath $wingetFallback -PathType Leaf) {
        return $wingetFallback
    }
    $wingetRoot = Join-Path $env:LOCALAPPDATA 'Microsoft\WinGet\Packages'
    if (Test-Path -LiteralPath $wingetRoot -PathType Container) {
        $found = Get-ChildItem -LiteralPath $wingetRoot -Filter 'cloudflared.exe' -Recurse -File -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($found) {
            return $found.FullName
        }
    }
    return $null
}

function Read-LogTextSafe {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path -PathType Leaf)) {
        return ''
    }
    try {
        $fs = [System.IO.File]::Open($Path, [System.IO.FileMode]::Open, [System.IO.FileAccess]::Read, [System.IO.FileShare]::ReadWrite)
        try {
            $sr = New-Object System.IO.StreamReader($fs, [System.Text.Encoding]::UTF8)
            try {
                return $sr.ReadToEnd()
            }
            finally {
                $sr.Dispose()
            }
        }
        finally {
            $fs.Dispose()
        }
    }
    catch {
        return ''
    }
}

function Test-BackendHealth {
    param(
        [string]$Url,
        [int]$TimeoutSec = 3
    )
    try {
        $resp = Invoke-WebRequest -UseBasicParsing -Uri $Url -Method Get -TimeoutSec $TimeoutSec -ErrorAction Stop
        if ($resp.StatusCode -ne 200) {
            return $false
        }
        $data = $resp.Content | ConvertFrom-Json
        if ($null -eq $data -or $data.ok -ne $true) {
            return $false
        }
        return $true
    }
    catch {
        return $false
    }
}

# 1. Verify Python venv
Write-Step "Verifying Python virtual environment, Ollama, and cloudflared"
if (-not (Test-Path -LiteralPath $PythonExe -PathType Leaf)) {
    throw "Virtual environment Python not found at '$PythonExe'."
}
Write-Host "  [OK] Python: $PythonExe" -ForegroundColor Green

# Check Ollama (non-fatal warning if offline)
try {
    $ollamaResp = Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:11434/api/tags' -Method Get -TimeoutSec 3 -ErrorAction Stop
    if ($ollamaResp.StatusCode -eq 200) {
        Write-Host "  [OK] Ollama reachable on http://127.0.0.1:11434" -ForegroundColor Green
    }
    else {
        Write-Warning "Ollama returned HTTP $($ollamaResp.StatusCode) at http://127.0.0.1:11434. Continuing with deterministic NLP fallback."
    }
}
catch {
    Write-Warning "Ollama is offline or unreachable at http://127.0.0.1:11434. Continuing with deterministic NLP fallback."
}

# Verify cloudflared.exe
$CloudflaredExe = Resolve-CloudflaredPath
if (-not $CloudflaredExe) {
    throw "cloudflared.exe not found in PATH or WinGet packages directory. Install Cloudflare.cloudflared first."
}
Write-Host "  [OK] cloudflared: $CloudflaredExe" -ForegroundColor Green

# Resolve mirror_server.py backend & model flags cleanly
$ResolvedBackend = $Backend.Trim().ToLowerInvariant()
if ($ResolvedBackend -eq 'auto' -or [string]::IsNullOrWhiteSpace($ResolvedBackend)) {
    $ResolvedBackend = 'dshow'
}
if ($ResolvedBackend -notin @('dshow', 'msmf', 'any')) {
    throw "Unsupported -Backend '$Backend'. Expected 'auto', 'dshow', 'msmf', or 'any'."
}

$WhisperModels = @('tiny', 'tiny.en', 'base', 'base.en', 'small', 'small.en', 'medium', 'medium.en', 'large', 'large-v2', 'large-v3')
$ResolvedOllamaModel = $OllamaModel
if ($Model -and $Model.Trim() -ne '') {
    if ($Model.Trim() -in $WhisperModels) {
        $env:DEFAULT_WHISPER_MODEL = $Model.Trim()
    }
    else {
        $ResolvedOllamaModel = $Model.Trim()
    }
}

# 2. Build frontend BEFORE writing runtime-config.json (vite.config.ts sets emptyOutDir: true)
if (-not $SkipBuild) {
    Write-Step "Building frontend bundle (npm --prefix frontend run build)"
    & npm --prefix $FrontendDir run build
    if ($LASTEXITCODE -ne 0) {
        throw "Frontend build failed with exit code $LASTEXITCODE"
    }
}
else {
    Write-Step "Skipping frontend build (-SkipBuild)"
}

$DistIndex = Join-Path $DistDir 'index.html'
if (-not (Test-Path -LiteralPath $DistIndex -PathType Leaf)) {
    throw "Built frontend entry not found at '$DistIndex'. Run without -SkipBuild first."
}

# Set PYTHONPATH for mirror_server.py
$env:PYTHONPATH = ".;MagicMirror_Visualisation;magic_mirror_nlp/nlp/sandbox;magic_mirror_nlp/nlp"

$TempDir = [System.IO.Path]::GetTempPath()
$RunId = "$PID-$([DateTime]::UtcNow.ToString('yyyyMMddHHmmss'))"
$ServerOutLog = Join-Path $TempDir "magic-mirror-server-$RunId-out.log"
$ServerErrLog = Join-Path $TempDir "magic-mirror-server-$RunId-err.log"
$TunnelOutLog = Join-Path $TempDir "magic-mirror-cloudflared-$RunId-out.log"
$TunnelErrLog = Join-Path $TempDir "magic-mirror-cloudflared-$RunId-err.log"

$ServerProc = $null
$TunnelProc = $null

try {
    # 3. Start mirror_server.py and wait for /api/health
    Write-Step "Starting mirror_server.py on http://127.0.0.1:$Port (backend=$ResolvedBackend, ollama=$ResolvedOllamaModel)"
    $ServerArgs = @(
        'mirror_server.py',
        '--host', '127.0.0.1',
        '--port', "$Port",
        '--device', "$Device",
        '--backend', $ResolvedBackend,
        '--mic-device', "$MicDevice",
        '--model', $ResolvedOllamaModel,
        '--no-browser'
    )
    $ServerProc = Start-Process -FilePath $PythonExe `
        -ArgumentList $ServerArgs `
        -WorkingDirectory $RepoRoot `
        -RedirectStandardOutput $ServerOutLog `
        -RedirectStandardError $ServerErrLog `
        -PassThru `
        -WindowStyle Hidden

    $LocalHealthUrl = "http://127.0.0.1:$Port/api/health"
    $ServerReady = $false
    $ServerDeadline = (Get-Date).AddSeconds(90)
    while ((Get-Date) -lt $ServerDeadline) {
        if ($ServerProc.HasExited) {
            $errText = Read-LogTextSafe -Path $ServerErrLog
            $outText = Read-LogTextSafe -Path $ServerOutLog
            throw "mirror_server.py exited early with code $($ServerProc.ExitCode).`n$outText`n$errText"
        }
        if (Test-BackendHealth -Url $LocalHealthUrl -TimeoutSec 2) {
            $ServerReady = $true
            break
        }
        Start-Sleep -Milliseconds 500
    }
    if (-not $ServerReady) {
        $errText = Read-LogTextSafe -Path $ServerErrLog
        throw "Timed out waiting for $LocalHealthUrl to report ok=true.`n$errText"
    }
    Write-Host "  [OK] Local mirror_server.py healthy at $LocalHealthUrl" -ForegroundColor Green

    # 4. Start cloudflared tunnel with redirected log files and poll asynchronously
    Write-Step "Starting Cloudflare Tunnel -> http://127.0.0.1:$Port"
    $TunnelArgs = @(
        'tunnel',
        '--no-autoupdate',
        '--url', "http://127.0.0.1:$Port"
    )
    $TunnelProc = Start-Process -FilePath $CloudflaredExe `
        -ArgumentList $TunnelArgs `
        -WorkingDirectory $RepoRoot `
        -RedirectStandardOutput $TunnelOutLog `
        -RedirectStandardError $TunnelErrLog `
        -PassThru `
        -WindowStyle Hidden

    $TunnelUrl = $null
    $TunnelRegex = 'https://[a-zA-Z0-9-]+\.trycloudflare\.com'
    $TunnelDeadline = (Get-Date).AddSeconds(45)
    while ((Get-Date) -lt $TunnelDeadline) {
        if ($TunnelProc.HasExited) {
            $tErr = Read-LogTextSafe -Path $TunnelErrLog
            $tOut = Read-LogTextSafe -Path $TunnelOutLog
            throw "cloudflared exited early with code $($TunnelProc.ExitCode).`n$tOut`n$tErr"
        }
        $combined = (Read-LogTextSafe -Path $TunnelOutLog) + "`n" + (Read-LogTextSafe -Path $TunnelErrLog)
        $m = [regex]::Match($combined, $TunnelRegex)
        if ($m.Success) {
            $TunnelUrl = $m.Value.TrimEnd('/')
            break
        }
        Start-Sleep -Milliseconds 500
    }
    if (-not $TunnelUrl) {
        $tErr = Read-LogTextSafe -Path $TunnelErrLog
        throw "Timed out waiting for trycloudflare.com URL in cloudflared logs.`n$tErr"
    }
    Write-Host "  [OK] Tunnel URL: $TunnelUrl" -ForegroundColor Green

    # 5. Write frontend/dist/runtime-config.json (UTF-8 without BOM) AFTER build
    $RuntimeConfigPath = Join-Path $DistDir 'runtime-config.json'
    $RuntimeConfigJson = (@{ backendUrl = $TunnelUrl } | ConvertTo-Json -Compress)
    $Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($RuntimeConfigPath, "$RuntimeConfigJson`n", $Utf8NoBom)
    Write-Host "  [OK] Wrote $RuntimeConfigPath -> $RuntimeConfigJson" -ForegroundColor Green

    # 6. Deploy to Cloudflare Pages unless -SkipDeploy
    if (-not $SkipDeploy) {
        Write-Step "Deploying frontend/dist to Cloudflare Pages ($ProjectName, branch $BranchName)"
        Push-Location $FrontendDir
        try {
            & npx wrangler pages deploy dist --project-name $ProjectName --branch $BranchName
            if ($LASTEXITCODE -ne 0) {
                throw "Wrangler pages deploy failed with exit code $LASTEXITCODE"
            }
        }
        finally {
            Pop-Location
        }
    }
    else {
        Write-Step "Skipping Cloudflare Pages deploy (-SkipDeploy)"
    }

    # 7. Verify public tunnel /api/health
    $PublicHealthUrl = "$TunnelUrl/api/health"
    Write-Step "Verifying tunnel endpoint $PublicHealthUrl"
    $TunnelHealthy = $false
    $HealthDeadline = (Get-Date).AddSeconds(30)
    while ((Get-Date) -lt $HealthDeadline) {
        if (Test-BackendHealth -Url $PublicHealthUrl -TimeoutSec 4) {
            $TunnelHealthy = $true
            break
        }
        Start-Sleep -Seconds 1
    }
    if (-not $TunnelHealthy) {
        Write-Warning "Tunnel URL $PublicHealthUrl did not return 200 JSON yet (DNS/edge propagation may still be completing)."
    }
    else {
        Write-Host "  [OK] Verified $PublicHealthUrl -> 200 JSON ok=true" -ForegroundColor Green
    }

    $LiveUrl = "$PagesBaseUrl/?backend=$TunnelUrl"
    Write-Host ""
    Write-Host "============================================================" -ForegroundColor Green
    Write-Host "  Magic Mirror Live!" -ForegroundColor Green
    Write-Host "  Live URL:    $LiveUrl" -ForegroundColor White
    Write-Host "  Tunnel URL:  $TunnelUrl" -ForegroundColor White
    Write-Host "  Local API:   http://127.0.0.1:$Port" -ForegroundColor White
    Write-Host "  Press Ctrl+C to stop tunnel and backend server." -ForegroundColor Yellow
    Write-Host "============================================================" -ForegroundColor Green

    if (-not $NoBrowser) {
        Start-Process $LiveUrl | Out-Null
    }

    # Keep alive while monitoring child processes
    while ($true) {
        if ($ServerProc.HasExited) {
            $errText = Read-LogTextSafe -Path $ServerErrLog
            throw "mirror_server.py stopped unexpectedly (exit code $($ServerProc.ExitCode)).`n$errText"
        }
        if ($TunnelProc.HasExited) {
            $tErr = Read-LogTextSafe -Path $TunnelErrLog
            throw "cloudflared stopped unexpectedly (exit code $($TunnelProc.ExitCode)).`n$tErr"
        }
        Start-Sleep -Seconds 1
    }
}
finally {
    Write-Step "Shutting down Magic Mirror live processes"
    if ($null -ne $TunnelProc -and -not $TunnelProc.HasExited) {
        try {
            Stop-Process -Id $TunnelProc.Id -Force -ErrorAction SilentlyContinue
        }
        catch {}
    }
    if ($null -ne $ServerProc -and -not $ServerProc.HasExited) {
        try {
            Stop-Process -Id $ServerProc.Id -Force -ErrorAction SilentlyContinue
        }
        catch {}
    }
    foreach ($logFile in @($ServerOutLog, $ServerErrLog, $TunnelOutLog, $TunnelErrLog)) {
        if (Test-Path -LiteralPath $logFile -PathType Leaf) {
            Remove-Item -LiteralPath $logFile -Force -ErrorAction SilentlyContinue
        }
    }
}
