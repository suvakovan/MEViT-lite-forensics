# Reproducible NSIS 3.13 installer builder for ConvFormer-Nano v1.0.0 (Phase 11C)
param(
    [int]$DictSizeMB = 64,
    [switch]$SkipVerify
)
$ErrorActionPreference = "Stop"

$RepoRoot    = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$PayloadDir  = Join-Path $RepoRoot "dist\ConvFormer-Nano"
$ManifestTxt = Join-Path $RepoRoot "dist\ConvFormer-Nano_SHA256_MANIFEST.txt"
$BuildReport = Join-Path $RepoRoot "dist\phase11b_build_report.json"
$IncDir      = Join-Path $RepoRoot "build"
$OutDir      = Join-Path $RepoRoot "dist\installer"
$NsiScript   = Join-Path $PSScriptRoot "ConvFormer-Nano.nsi"
$MakeNsis    = "C:\Program Files (x86)\NSIS\makensis.exe"
$BuildPy     = Join-Path $env:LOCALAPPDATA "ConvFormer-Desktop-Build\Scripts\python.exe"

if (-not (Test-Path $MakeNsis)) { throw "NSIS compiler not found at: $MakeNsis" }
if (-not (Test-Path $PayloadDir)) { throw "Phase 11B payload missing: $PayloadDir" }
if (-not (Test-Path $ManifestTxt)) { throw "Phase 11B SHA-256 manifest missing: $ManifestTxt" }
if (-not (Test-Path $BuildReport)) { throw "Phase 11B build report missing: $BuildReport" }
if (-not (Test-Path $BuildPy)) { throw "Desktop build Python not found: $BuildPy" }

New-Item -ItemType Directory -Force -Path $IncDir | Out-Null
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

Write-Host "Verifying Phase 11B payload manifest and generating explicit NSIS file lists..."
$GenPy = Join-Path $PSScriptRoot "generate_payload_list.py"
& $BuildPy $GenPy $PayloadDir $ManifestTxt $IncDir
if ($LASTEXITCODE -ne 0) { throw "Payload verification / NSIS list generation failed." }

$LogFile = Join-Path $OutDir "installer_build.log"
Write-Host "Compiling NSIS installer (SOLID LZMA, dict=${DictSizeMB} MB) -> $OutDir ..."
$sw = [System.Diagnostics.Stopwatch]::StartNew()
$prevPref = $ErrorActionPreference
$ErrorActionPreference = "Continue"
& $MakeNsis /V3 /INPUTCHARSET UTF8 "/DLZMA_DICT_MB=$DictSizeMB" "/DPAYLOAD_ROOT=$PayloadDir" "/DOUTPUT_DIR=$OutDir" "/DBUILD_INC_DIR=$IncDir" $NsiScript 2>&1 | Tee-Object -FilePath $LogFile
$nsisExit = $LASTEXITCODE
$ErrorActionPreference = $prevPref
$sw.Stop()
if ($nsisExit -ne 0) { throw "makensis failed with exit code $nsisExit. See $LogFile" }

$BuildSec = [math]::Round($sw.Elapsed.TotalSeconds, 2)
Write-Host "NSIS compilation succeeded in $BuildSec s"

if (-not $SkipVerify) {
    $VerifyPy = Join-Path $PSScriptRoot "verify_installer.py"
    & $BuildPy $VerifyPy --dict-size-mb $DictSizeMB --build-seconds $BuildSec
    if ($LASTEXITCODE -ne 0) { throw "Installer verification failed." }
}
