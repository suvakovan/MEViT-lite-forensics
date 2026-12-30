# Reproducible NSIS 3.13 installer builder for ConvFormer-Nano v1.1.0 (Phase 12G)
# Preserves dist/installer/ConvFormer-Nano-Setup-v1.0.0-x64.exe completely untouched.
param(
    [int]$DictSizeMB = 64,
    [switch]$SkipVerify
)
$ErrorActionPreference = "Stop"

$RepoRoot    = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$PayloadDir  = Join-Path $RepoRoot "dist\v1.1.0\ConvFormer-Nano"
$ManifestTxt = Join-Path $RepoRoot "dist\v1.1.0\ConvFormer-Nano_SHA256_MANIFEST.txt"
$BuildReport = Join-Path $RepoRoot "dist\v1.1.0\phase12g_build_report.json"
$IncDir      = Join-Path $RepoRoot "build\v1.1.0"
$OutDir      = Join-Path $RepoRoot "dist\v1.1.0\installer"
$NsiScript   = Join-Path $PSScriptRoot "ConvFormer-Nano.nsi"
$MakeNsis    = "C:\Program Files (x86)\NSIS\makensis.exe"
$BuildPy     = Join-Path $env:LOCALAPPDATA "ConvFormer-Desktop-Build\Scripts\python.exe"

if (-not (Test-Path $MakeNsis)) { throw "NSIS compiler not found: $MakeNsis" }
if (-not (Test-Path $PayloadDir)) { throw "v1.1.0 payload missing: $PayloadDir" }
if (-not (Test-Path $ManifestTxt)) { throw "v1.1.0 manifest missing: $ManifestTxt" }
if (-not (Test-Path $BuildReport)) { throw "v1.1.0 build report missing: $BuildReport" }

New-Item -ItemType Directory -Force -Path $IncDir | Out-Null
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

Write-Host "Verifying v1.1.0 payload manifest and generating explicit NSIS file lists..."
& $BuildPy (Join-Path $PSScriptRoot "generate_payload_list.py") $PayloadDir $ManifestTxt $IncDir
if ($LASTEXITCODE -ne 0) { throw "Payload verification / NSIS list generation failed." }

$LogFile = Join-Path $OutDir "installer_build.log"
Write-Host "Compiling ConvFormer-Nano-Setup-v1.1.0-x64.exe (SOLID LZMA, dict=${DictSizeMB} MB)..."
$sw = [System.Diagnostics.Stopwatch]::StartNew()
$prevPref = $ErrorActionPreference
$ErrorActionPreference = "Continue"
& $MakeNsis /V3 /INPUTCHARSET UTF8 `
    "/DPRODUCT_VERSION=1.1.0" `
    "/DPRODUCT_FILE_VERSION=1.1.0.0" `
    "/DINSTALLER_OUT_NAME=ConvFormer-Nano-Setup-v1.1.0-x64.exe" `
    "/DLZMA_DICT_MB=$DictSizeMB" `
    "/DPAYLOAD_ROOT=$PayloadDir" `
    "/DOUTPUT_DIR=$OutDir" `
    "/DBUILD_INC_DIR=$IncDir" `
    $NsiScript 2>&1 | Tee-Object -FilePath $LogFile
$nsisExit = $LASTEXITCODE
$ErrorActionPreference = $prevPref
$sw.Stop()
if ($nsisExit -ne 0) { throw "makensis failed with exit code $nsisExit. See $LogFile" }

$BuildSec = [math]::Round($sw.Elapsed.TotalSeconds, 2)
Write-Host "NSIS v1.1.0 compilation succeeded in $BuildSec s"

if (-not $SkipVerify) {
    & $BuildPy (Join-Path $PSScriptRoot "verify_installer_v110.py") --dict-size-mb $DictSizeMB --build-seconds $BuildSec
    if ($LASTEXITCODE -ne 0) { throw "v1.1.0 installer verification failed." }
}
