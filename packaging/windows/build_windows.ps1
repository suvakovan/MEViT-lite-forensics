# Reproducible PyInstaller ONE-DIRECTORY build script for ConvFormer-Nano v1.0.0
# Preserves unrelated files in dist/ (e.g., Phase 10 ZIP archives).
param(
    [switch]$SkipVerify
)
$ErrorActionPreference = "Stop"

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$BuildPy  = Join-Path $env:LOCALAPPDATA "ConvFormer-Desktop-Build\Scripts\python.exe"
$SpecFile = Join-Path $PSScriptRoot "ConvFormer-Nano.spec"
$WorkDir  = Join-Path $RepoRoot "build\ConvFormer-Nano"
$OutDist  = Join-Path $RepoRoot "dist"
$AppDist  = Join-Path $OutDist "ConvFormer-Nano"

if (-not (Test-Path $BuildPy)) {
    throw "Desktop build environment not found: $BuildPy"
}
if (-not (Test-Path $SpecFile)) {
    throw "PyInstaller spec not found: $SpecFile"
}

Write-Host "Checking desktop build environment integrity..."
& $BuildPy -m pip check
if ($LASTEXITCODE -ne 0) { throw "pip check failed." }

Write-Host "Removing only previous ConvFormer-Nano build artifacts (preserving dist/*.zip)..."
if (Test-Path $WorkDir) { Remove-Item $WorkDir -Recurse -Force }
if (Test-Path $AppDist) { Remove-Item $AppDist -Recurse -Force }

$Stopwatch = [System.Diagnostics.Stopwatch]::StartNew()
& $BuildPy -m PyInstaller --noconfirm --clean --workpath (Join-Path $RepoRoot "build") --distpath $OutDist $SpecFile
if ($LASTEXITCODE -ne 0) { throw "PyInstaller build failed with exit code $LASTEXITCODE" }
$Stopwatch.Stop()

$BuildSeconds = [math]::Round($Stopwatch.Elapsed.TotalSeconds, 2)
Write-Host "PyInstaller build succeeded in $BuildSeconds s -> $AppDist\ConvFormer-Nano.exe"

if (-not $SkipVerify) {
    $VerifyScript = Join-Path $PSScriptRoot "verify_build.py"
    & $BuildPy $VerifyScript --build-seconds $BuildSeconds
    if ($LASTEXITCODE -ne 0) { throw "Post-build verification failed with exit code $LASTEXITCODE" }
}
