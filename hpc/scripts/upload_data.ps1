#!/usr/bin/env pwsh
# =============================================================================
# upload_data.ps1 - Upload the IMOS wave project to Bunya HPC scratch.
#
# Windows does NOT have rsync, so the previous version opened one scp/ssh
# connection PER FILE (30+ round trips). This version stages everything in a
# local temp directory and pushes it in ONE ssh connection:
#
#     tar -cf - -C <stage> . | ssh ... "mkdir -p ... && tar -xf - -C <remote>"
#
# The pipe runs through cmd.exe because Windows PowerShell 5.1 corrupts
# binary streams piped between native commands.
#
# NOTE: the SSH key must be passphrase-free - the stdin stream is occupied by
# the tar payload, so an interactive passphrase prompt cannot appear.
#
# Usage:
#   .\scripts\upload_data.ps1 -BunyaUser "uqjdoe1"
#   .\scripts\upload_data.ps1 -BunyaUser "uqjdoe1" -SkipData   # code/config only
# =============================================================================
param(
    [Parameter(Mandatory=$true)][string]$BunyaUser,
    [string]$SshKey = "$env:USERPROFILE\.ssh\bunya_ed25519",
    [string]$RemoteDir = "/scratch/user/$BunyaUser/imos_wave",
    [switch]$SkipData
)

$ErrorActionPreference = "Stop"
$BunyaHost = "bunya.rcc.uq.edu.au"
$Target = "${BunyaUser}@${BunyaHost}"
$repoDir = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)   # repo root
$hpcDir  = Split-Path -Parent $PSScriptRoot                        # hpc/
$srcDir  = Join-Path $hpcDir "src"
# report configs live in <repo>/config, the experiment matrix in <hpc>/config
$cfgDirs = @((Join-Path $repoDir "config"), (Join-Path $hpcDir "config"))
$csvPath = Join-Path $repoDir "cleaned_data_merged.csv"

Write-Host "=== Upload to Bunya HPC (single SSH connection) ==="
Write-Host "User:   $BunyaUser"
Write-Host "Remote: $RemoteDir"

# ---------------------------------------------------------------- stage
$stage = Join-Path $env:TEMP ("imos_upload_" + [guid]::NewGuid().ToString("N").Substring(0, 8))
New-Item -ItemType Directory -Force "$stage\src\models", "$stage\scripts", "$stage\config", "$stage\hpc" | Out-Null

Write-Host ""
Write-Host "[1/4] Staging files locally in $stage ..."

# dataset (16 MB)
if (-not $SkipData) {
    if (Test-Path $csvPath) {
        Copy-Item $csvPath "$stage\cleaned_data_merged.csv"
        Write-Host "      staged: cleaned_data_merged.csv"
    } else {
        Write-Host "      WARNING: $csvPath not found - generate with python scripts/export_for_hpc.py"
    }
} else {
    Write-Host "      dataset skipped (-SkipData)"
}

# pipeline source (src/*.py + src/models/*.py)
foreach ($f in (Get-ChildItem $srcDir -Filter "*.py")) {
    Copy-Item $f.FullName "$stage\src\"
}
foreach ($f in (Get-ChildItem (Join-Path $srcDir "models") -Filter "*.py")) {
    Copy-Item $f.FullName "$stage\src\models\"
}
$nSrc = (Get-ChildItem "$stage\src" -Recurse -Filter "*.py").Count
Write-Host "      staged: src/ ($nSrc python files)"

# job scripts + tests + environment
foreach ($name in @("run_job.slurm", "env_check.py", "smoke_test.py", "extended_test.py",
                    "Pipeline_libraries_test.py", "verify_matrix.py", "probe_models.py",
                    "setup_conda.sh", "profile_bg.py", "environment.yml",
                    "requirements-report.txt")) {
    $p = if ($name -eq "environment.yml") { Join-Path $hpcDir $name }
         elseif ($name -eq "requirements-report.txt") { Join-Path $repoDir $name }
         else { Join-Path $PSScriptRoot $name }
    if (Test-Path $p) { Copy-Item $p "$stage\scripts\" }
    else { Write-Host "      WARNING: $name not found (skipped)" }
}
$nScripts = (Get-ChildItem "$stage\scripts" -File).Count
Write-Host "      staged: scripts/ ($nScripts files)"

# config (reporting + experiment matrix; searched in both locations)
foreach ($name in @("report_config.yaml", "report_config_hpc.yaml", "experiments.yaml")) {
    $p = $null
    foreach ($d in $cfgDirs) {
        $cand = Join-Path $d $name
        if (Test-Path $cand) { $p = $cand; break }
    }
    if ($p) { Copy-Item $p "$stage\config\" }
    else { Write-Host "      WARNING: config/$name not found (skipped)" }
}

# hpc reporting package
if (Test-Path (Join-Path $hpcDir "reporting")) {
    Copy-Item (Join-Path $hpcDir "reporting") "$stage\hpc\reporting" -Recurse -Force
}
if (Test-Path (Join-Path $hpcDir "__init__.py")) {
    Copy-Item (Join-Path $hpcDir "__init__.py") "$stage\hpc\"
}
Write-Host "      staged: hpc/"

# ---------------------------------------------------------------- upload
Write-Host ""
Write-Host "[2/4] Uploading everything over ONE ssh connection ..."

$tarExe = Join-Path $env:SystemRoot "System32\tar.exe"
if (-not (Test-Path $tarExe)) { $tarExe = "tar" }

# The remote command creates the new subdirs, extracts the stream into the
# scratch root, and prints a summary - all on the same connection.
# NOTE: the SSH key must be passphrase-free - the stdin stream is occupied by
# the tar payload, so an interactive passphrase prompt cannot appear.
$remoteCmd = "mkdir -p {0}/src/models {0}/hpc/reporting {0}/config && " +
             "tar -xf - -C {0} && " +
             "ls {0}/src/models && du -sh {0}/cleaned_data_merged.csv 2>/dev/null; echo UPLOAD_OK" -f $RemoteDir
$pipe = '"{0}" -cf - -C "{1}" . | ssh -i "{2}" {3} "{4}"' -f $tarExe, $stage, $SshKey, $Target, $remoteCmd
cmd /c $pipe
if ($LASTEXITCODE -ne 0) { Write-Host "UPLOAD FAILED (exit $LASTEXITCODE)"; exit 1 }

# -------------------------------------------------------- hf token (optional)
$localToken = Join-Path $env:USERPROFILE ".hf_token"
if (Test-Path $localToken) {
    Write-Host ""
    Write-Host "[2b/4] Uploading HF token to remote HOME (~/.hf_token, chmod 600) ..."
    scp -i $SshKey $localToken "${Target}:.hf_token"
    if ($LASTEXITCODE -eq 0) {
        ssh -i $SshKey $Target "chmod 600 ~/.hf_token && echo TOKEN_INSTALLED"
    } else {
        Write-Host "      WARNING: token upload failed - store it manually on Bunya (~/.hf_token)"
    }
} else {
    Write-Host ""
    Write-Host "[2b/4] No local token file at $localToken - create it once (see notes) and re-run"
}

# ---------------------------------------------------------------- cleanup
Write-Host ""
Write-Host "[3/4] Cleaning up staging directory ..."
Remove-Item $stage -Recurse -Force

# ---------------------------------------------------------------- done
Write-Host ""
Write-Host "[4/4] === DONE ==="
Write-Host ""
Write-Host "Verify on Bunya:"
Write-Host "  ssh -i $SshKey ${Target} 'ls -lh $RemoteDir/ && ls $RemoteDir/src/models && ls $RemoteDir/config'"
Write-Host ""
Write-Host "Storage check:"
Write-Host "  ssh -i $SshKey ${Target} rquota"
