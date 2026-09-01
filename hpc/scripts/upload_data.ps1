# =============================================================================
# upload_data.ps1 — Upload data to Bunya HPC (Windows PowerShell)
#
# Windows does NOT have rsync. Uses scp for uploads.
#
# Run from PowerShell:
#   .\scripts\upload_data.ps1 -BunyaUser "uqjdoe1"
#
# Sources (UQ RCC hpc-docs):
#   - Bunya-User-Guide.md: Jobs MUST run from /scratch/user/$USER
# =============================================================================
param(
    [Parameter(Mandatory=$true)]
    [string]$BunyaUser,

    [string]$SshKey = "$env:USERPROFILE\.ssh\bunya_ed25519",

    [string]$BunyaHost = "bunya.rcc.uq.edu.au",

    [string]$RemoteDir = "/scratch/user/$BunyaUser/imos_wave"
)

$ErrorActionPreference = "Stop"

Write-Host "=== Upload Data to Bunya HPC (Windows) ==="
Write-Host "User:   $BunyaUser"
Write-Host "Remote: ${BunyaUser}@${BunyaHost}:$RemoteDir"
Write-Host ""

$Target = "${BunyaUser}@${BunyaHost}"

# Step 1: Create remote directory structure
Write-Host "[1/4] Creating remote directory..."
ssh -i "$SshKey" "$Target" "mkdir -p $RemoteDir/logs $RemoteDir/outputs $RemoteDir/checkpoints $RemoteDir/src $RemoteDir/scripts"
Write-Host "      Created: $RemoteDir"

# Step 2: Upload CSV data
Write-Host ""
Write-Host "[2/4] Uploading cleaned_data_merged.csv..."
$csvPath = Join-Path (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)) "cleaned_data_merged.csv"

if (Test-Path $csvPath) {
    $csvSize = [math]::Round((Get-Item $csvPath).Length / 1MB, 1)
    Write-Host "      File: $csvPath ($csvSize MB)"
    scp -i "$SshKey" $csvPath "${Target}:${RemoteDir}/"
    Write-Host "      Uploaded!"
} else {
    Write-Host "      WARNING: $csvPath not found!"
    Write-Host "      Generate it with:  python scripts/export_for_hpc.py"
}

# Step 3: Upload pipeline source
Write-Host ""
Write-Host "[3/4] Uploading pipeline source code..."
$srcDir = Join-Path (Split-Path -Parent $PSScriptRoot) "src"

if (Test-Path $srcDir) {
    $pyFiles = Get-ChildItem -Path $srcDir -Filter "*.py"
    foreach ($file in $pyFiles) {
        $localPath = $file.FullName
        Write-Host "      Uploading: $($file.Name)"
        scp -i "$SshKey" "$localPath" "${Target}:${RemoteDir}/src/"
    }
    Write-Host "      Source code uploaded!"
} else {
    Write-Host "      WARNING: src/ directory not found at $srcDir"
}

# Step 4: Upload job scripts (slurm, tests, conda setup, environment.yml, profiler)
Write-Host ""
Write-Host "[4/5] Uploading job scripts..."
$scriptNames = @("run_job.slurm", "env_check.py", "smoke_test.py", "extended_test.py",
                 "Pipeline_libraries_test.py", "setup_conda.sh", "environment.yml",
                 "profile_bg.py")
$envYmlPath = Join-Path (Split-Path -Parent $PSScriptRoot) "environment.yml"
foreach ($name in $scriptNames) {
    if ($name -eq "environment.yml") { $localPath = $envYmlPath }
    else                              { $localPath = Join-Path $PSScriptRoot $name }
    if (Test-Path $localPath) {
        Write-Host "      Uploading: $name"
        scp -i "$SshKey" "$localPath" "${Target}:${RemoteDir}/scripts/"
    } else {
        Write-Host "      WARNING: $name not found (skipped)"
    }
}
Write-Host "      Job scripts uploaded!"

# Step 5: Upload the reporting system (hpc/reporting, config, requirements)
Write-Host ""
Write-Host "[5/5] Uploading reporting system..."
$hpcDir = Split-Path -Parent $PSScriptRoot                 # hpc/
$repoDir = Split-Path -Parent $hpcDir                       # repo root
ssh -i "$SshKey" "$Target" "mkdir -p $RemoteDir/hpc/reporting $RemoteDir/config"

$reportingDir = Join-Path $hpcDir "reporting"
if (Test-Path $reportingDir) {
    scp -i "$SshKey" -r "$reportingDir" "${Target}:${RemoteDir}/hpc/"
    Write-Host "      Uploaded: hpc/reporting/"
} else {
    Write-Host "      WARNING: hpc/reporting/ not found"
}
scp -i "$SshKey" (Join-Path $hpcDir "__init__.py") "${Target}:${RemoteDir}/hpc/"
foreach ($f in @("config/report_config.yaml", "config/report_config_hpc.yaml",
                 "requirements-report.txt")) {
    $localPath = Join-Path $repoDir ($f -replace "/", "\")
    if (Test-Path $localPath) {
        $remotePath = if ($f -like "config/*") { "${Target}:${RemoteDir}/config/" }
                      else                      { "${Target}:${RemoteDir}/scripts/" }
        scp -i "$SshKey" "$localPath" "$remotePath"
        Write-Host "      Uploaded: $f"
    }
}
Write-Host "      Reporting system uploaded!"

Write-Host ""
Write-Host "=== DONE ==="
Write-Host ""
Write-Host "Verify on Bunya:"
Write-Host "  ssh -i $SshKey ${Target} 'ls -lh $RemoteDir/'"
Write-Host "  ssh -i $SshKey ${Target} rquota"
