<#
.SYNOPSIS
    Builds, validates, and deploys Magic Mirror static frontend to Cloudflare Pages (loadingg.xyz).
.DESCRIPTION
    1. Runs frontend unit tests (`npm run test:unit`) unless -SkipTests is specified.
    2. Builds production bundle (`npm run build`) in `frontend/`.
    3. Optionally writes `frontend/dist/runtime-config.json` when `-BackendUrl` is provided.
    4. Verifies Cloudflare Pages bundle invariants:
       - `frontend/dist/_headers`
       - `frontend/dist/index.html`
       - `frontend/dist/assets/manifest.json`
       - Exactly 220 `.glb` files in `frontend/dist/assets/models/`
       - Every file in `frontend/dist/` strictly < 25 MiB (26,214,400 bytes)
    5. Deploys `frontend/dist` to Cloudflare Pages project `magic-mirror-loadingg` (branch `main`)
       unless -DryRun or -SkipDeploy is specified. Never runs `git push` or modifies git remotes.
#>
[CmdletBinding()]
param(
    [switch]$SkipTests,
    [switch]$DryRun,
    [switch]$SkipDeploy,
    [string]$BackendUrl = ""
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$MaxCloudflareFileBytes = 26214400 # 25 MiB (25 * 1024 * 1024)
$ExpectedGlbCount = 220
$ProjectName = 'magic-mirror-loadingg'
$BranchName = 'main'

$RepoRoot = $PSScriptRoot
$FrontendDir = Join-Path $RepoRoot 'frontend'
$DistDir = Join-Path $FrontendDir 'dist'

function Write-Step {
    param([string]$Message)
    Write-Host "`n==> $Message" -ForegroundColor Cyan
}

function Invoke-CheckedCommand {
    param(
        [string]$FilePath,
        [string[]]$Arguments,
        [string]$WorkingDirectory,
        [string]$FailureMessage
    )
    Push-Location $WorkingDirectory
    try {
        & $FilePath @Arguments
        if ($LASTEXITCODE -ne 0) {
            throw "$FailureMessage (exit code $LASTEXITCODE)"
        }
    }
    finally {
        Pop-Location
    }
}

function Show-WranglerAuthHelp {
    Write-Host ""
    Write-Host "Wrangler is not authenticated with Cloudflare." -ForegroundColor Yellow
    Write-Host "To log in and deploy to loadingg.xyz (100% free tier):" -ForegroundColor Yellow
    Write-Host "  1. Run: npx wrangler login" -ForegroundColor White
    Write-Host "     (Opens your browser to authorize Wrangler with your Cloudflare account)" -ForegroundColor Gray
    Write-Host "  2. Or set environment variables for headless/CI auth:" -ForegroundColor White
    Write-Host '     $env:CLOUDFLARE_API_TOKEN = "<your-pages-edit-token>"' -ForegroundColor Gray
    Write-Host '     $env:CLOUDFLARE_ACCOUNT_ID = "<your-account-id>"' -ForegroundColor Gray
    Write-Host "  3. Then re-run: .\deploy_loadingg.ps1" -ForegroundColor White
    Write-Host ""
}

if (-not (Test-Path -LiteralPath $FrontendDir)) {
    throw "Frontend directory not found: $FrontendDir"
}

if (-not $SkipTests) {
    Write-Step "Running frontend unit tests (npm run test:unit)"
    Invoke-CheckedCommand `
        -FilePath 'npm' `
        -Arguments @('run', 'test:unit') `
        -WorkingDirectory $FrontendDir `
        -FailureMessage "Frontend unit tests failed"
}
else {
    Write-Step "Skipping unit tests (-SkipTests)"
}

Write-Step "Building production frontend bundle (npm run build)"
Invoke-CheckedCommand `
    -FilePath 'npm' `
    -Arguments @('run', 'build') `
    -WorkingDirectory $FrontendDir `
    -FailureMessage "Frontend build failed"

if (-not [string]::IsNullOrWhiteSpace($BackendUrl)) {
    $NormalizedBackendUrl = $BackendUrl.Trim().TrimEnd('/')
    if ($NormalizedBackendUrl -notmatch '^https?://') {
        throw "Invalid -BackendUrl '$BackendUrl': expected an http:// or https:// URL."
    }
    $RuntimeConfigPath = Join-Path $DistDir 'runtime-config.json'
    $RuntimeConfigJson = (@{ backendUrl = $NormalizedBackendUrl } | ConvertTo-Json -Compress)
    $Utf8NoBom = New-Object System.Text.UTF8Encoding($false)
    [System.IO.File]::WriteAllText($RuntimeConfigPath, "$RuntimeConfigJson`n", $Utf8NoBom)
    Write-Host "  [OK] Wrote $RuntimeConfigPath -> $RuntimeConfigJson" -ForegroundColor Green
}

Write-Step "Verifying Cloudflare Pages distribution invariants in frontend/dist"

$RequiredFiles = @(
    (Join-Path $DistDir '_headers'),
    (Join-Path $DistDir 'index.html'),
    (Join-Path (Join-Path $DistDir 'assets') 'manifest.json'),
    (Join-Path (Join-Path (Join-Path $DistDir 'assets') 'mediapipe') 'hand_landmarker.task')
)

foreach ($reqFile in $RequiredFiles) {
    if (-not (Test-Path -LiteralPath $reqFile -PathType Leaf)) {
        throw "Required build artifact missing: $reqFile"
    }
    Write-Host "  [OK] Found $reqFile" -ForegroundColor Green
}

$MediaPipeWasmDir = Join-Path (Join-Path (Join-Path $DistDir 'assets') 'mediapipe') 'wasm'
if (-not (Test-Path -LiteralPath $MediaPipeWasmDir -PathType Container)) {
    throw "Required MediaPipe WASM directory missing: $MediaPipeWasmDir"
}
$MediaPipeWasmFiles = @(Get-ChildItem -LiteralPath $MediaPipeWasmDir -Filter '*.wasm' -File)
if ($MediaPipeWasmFiles.Count -eq 0) {
    throw "No MediaPipe .wasm files found in $MediaPipeWasmDir"
}
Write-Host "  [OK] Verified $($MediaPipeWasmFiles.Count) MediaPipe .wasm file(s) in $MediaPipeWasmDir" -ForegroundColor Green

$ModelsDir = Join-Path (Join-Path $DistDir 'assets') 'models'
if (-not (Test-Path -LiteralPath $ModelsDir -PathType Container)) {
    throw "Required models directory missing: $ModelsDir"
}

$GlbFiles = @(Get-ChildItem -LiteralPath $ModelsDir -Recurse -Filter '*.glb' -File)
if ($GlbFiles.Count -ne $ExpectedGlbCount) {
    throw "Expected exactly $ExpectedGlbCount .glb files in $ModelsDir, found $($GlbFiles.Count)"
}
Write-Host "  [OK] Verified $($GlbFiles.Count) .glb models in $ModelsDir" -ForegroundColor Green

$AllDistFiles = @(Get-ChildItem -LiteralPath $DistDir -Recurse -File)
if ($AllDistFiles.Count -eq 0) {
    throw "No files found in distribution directory: $DistDir"
}

$OversizedFiles = @($AllDistFiles | Where-Object { $_.Length -ge $MaxCloudflareFileBytes })
if ($OversizedFiles.Count -gt 0) {
    Write-Host ""
    Write-Host "ERROR: Found $($OversizedFiles.Count) file(s) meeting or exceeding Cloudflare Pages 25 MiB ($MaxCloudflareFileBytes bytes) limit:" -ForegroundColor Red
    foreach ($bigFile in $OversizedFiles) {
        $sizeMiB = [Math]::Round($bigFile.Length / 1MB, 2)
        Write-Host ("  - {0} ({1} MiB / {2} bytes)" -f $bigFile.FullName, $sizeMiB, $bigFile.Length) -ForegroundColor Red
    }
    throw "Cloudflare Pages 25 MiB per-file limit exceeded. Remove oversized .wasm or bundle chunks before deploying."
}

$TotalBytes = ($AllDistFiles | Measure-Object -Property Length -Sum).Sum
$TotalMiB = [Math]::Round($TotalBytes / 1MB, 2)
$LargestFiles = @($AllDistFiles | Sort-Object -Property Length -Descending | Select-Object -First 3)

Write-Host "  [OK] All $($AllDistFiles.Count) files in frontend/dist are strictly < 25 MiB (total: $TotalMiB MiB)" -ForegroundColor Green
Write-Host "  Largest files:" -ForegroundColor Gray
foreach ($lf in $LargestFiles) {
    $lfMiB = [Math]::Round($lf.Length / 1MB, 2)
    $rel = $lf.FullName.Substring($DistDir.Length).TrimStart('\', '/')
    Write-Host ("    - {0} ({1} MiB)" -f $rel, $lfMiB) -ForegroundColor Gray
}

if ($DryRun -or $SkipDeploy) {
    $reason = if ($DryRun) { '-DryRun' } else { '-SkipDeploy' }
    Write-Step "Skipping Wrangler deployment ($reason)"
    Write-Host "Ready to deploy with: .\deploy_loadingg.ps1" -ForegroundColor Green
    exit 0
}

Write-Step "Checking Cloudflare Wrangler authentication"
Push-Location $RepoRoot
try {
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    $whoamiOutput = & npx wrangler whoami 2>&1
    $whoamiExit = $LASTEXITCODE
    $ErrorActionPreference = $prevPref

    $whoamiText = ($whoamiOutput | Out-String)
    if ($whoamiExit -ne 0 -or $whoamiText -match 'not authenticated' -or $whoamiText -match 'You are not logged in') {
        Show-WranglerAuthHelp
        throw "Wrangler authentication required before deploying."
    }

    Write-Step "Deploying frontend/dist to Cloudflare Pages ($ProjectName, branch $BranchName)"
    & npx wrangler pages deploy frontend/dist --project-name $ProjectName --branch $BranchName
    if ($LASTEXITCODE -ne 0) {
        Show-WranglerAuthHelp
        throw "Wrangler pages deploy failed with exit code $LASTEXITCODE"
    }
}
finally {
    Pop-Location
}

Write-Step "Deployment finished successfully! Verify https://loadingg.xyz/"
