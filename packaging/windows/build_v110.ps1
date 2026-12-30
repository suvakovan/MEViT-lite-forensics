# Version-isolated PyInstaller ONE-DIRECTORY build for ConvFormer-Nano v1.1.0 (Phase 12G)
# Preserves all original dist/ConvFormer-Nano/ (v1.0.0) artifacts intact.
param(
    [switch]$SkipVerify
)
$ErrorActionPreference = "Stop"

$RepoRoot   = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$BuildPy    = Join-Path $env:LOCALAPPDATA "ConvFormer-Desktop-Build\Scripts\python.exe"
$SpecFile   = Join-Path $PSScriptRoot "ConvFormer-Nano.spec"
$VerFile    = Join-Path $PSScriptRoot "version_info_v1_1_0.txt"
$WorkDir    = Join-Path $RepoRoot "build\v1.1.0"
$OutDist    = Join-Path $RepoRoot "dist\v1.1.0"
$AppDist    = Join-Path $OutDist "ConvFormer-Nano"

if (-not (Test-Path $BuildPy)) { throw "Desktop build environment not found: $BuildPy" }
if (-not (Test-Path $SpecFile)) { throw "Spec not found: $SpecFile" }
if (-not (Test-Path $VerFile)) { throw "Version resource not found: $VerFile" }

& $BuildPy -m pip check
if ($LASTEXITCODE -ne 0) { throw "pip check failed." }

New-Item -ItemType Directory -Force -Path $OutDist | Out-Null
if (Test-Path $WorkDir) { Remove-Item $WorkDir -Recurse -Force }
if (Test-Path $AppDist) { Remove-Item $AppDist -Recurse -Force }

$env:CFN_VERSION_INFO = $VerFile
$sw = [System.Diagnostics.Stopwatch]::StartNew()
& $BuildPy -m PyInstaller --noconfirm --clean --workpath $WorkDir --distpath $OutDist $SpecFile
$exitCode = $LASTEXITCODE
Remove-Item Env:\CFN_VERSION_INFO -ErrorAction SilentlyContinue
$sw.Stop()
if ($exitCode -ne 0) { throw "PyInstaller v1.1.0 build failed with exit code $exitCode" }

$BuildSeconds = [math]::Round($sw.Elapsed.TotalSeconds, 2)
Write-Host "PyInstaller v1.1.0 build succeeded in $BuildSeconds s -> $AppDist\ConvFormer-Nano.exe"

if (-not $SkipVerify) {
    $VerifyPy = Join-Path $PSScriptRoot "verify_build_v110.py"
    & $BuildPy $VerifyPy --app-dir $AppDist --build-seconds $BuildSeconds
    if ($LASTEXITCODE -ne 0) { throw "v1.1.0 post-build verification failed." }
}
