# =============================================================================
# setup_conda.ps1 — Set up conda environment on Bunya HPC (Windows PowerShell)
#
# Run from PowerShell:
#   .\scripts\setup_conda.ps1 -BunyaUser "uqjdoe1"
#
# Sources (UQ RCC hpc-docs):
#   - conda-environment.md: module load miniforge/26.1.0-0
#   - conda-environment.md: Build on epyc3 for max portability
#   - conda-environment.md: NEVER add conda init to .bashrc
# =============================================================================
param(
    [Parameter(Mandatory=$true)]
    [string]$BunyaUser,

    [string]$SshKey = "$env:USERPROFILE\.ssh\bunya_ed25519",

    [string]$BunyaHost = "bunya.rcc.uq.edu.au",

    [string]$RemoteDir = "/scratch/user/$BunyaUser/imos_wave",

    [string]$Account = ""
)

$ErrorActionPreference = "Stop"

Write-Host "=== Bunya Conda Environment Setup (Windows) ==="
Write-Host "User:    $BunyaUser"
Write-Host "Remote:  ${BunyaUser}@${BunyaHost}:$RemoteDir"
Write-Host "Python:  3.10 (matching your HPC version)"
Write-Host ""

$Target = "${BunyaUser}@${BunyaHost}"

# IMPORTANT: SLURM account is NOT your username!
# It's a project account starting with "a_" (e.g., a_uqjdoe1).
# Find it by running "groups" on Bunya and looking for entries starting with "a_".
Write-Host "NOTE: SLURM --account is NOT your username ($BunyaUser)."
Write-Host "      It MUST be a project account starting with 'a_' (e.g. a_uqjdoe1)."
Write-Host "      Find yours: ssh $Target 'groups'  and look for 'a_*'"
Write-Host ""

# Step 1: Upload setup_conda.sh to Bunya
# (environment.yml is uploaded to scripts/ by upload_data.ps1 — setup_conda.sh
# prefers it when present)
Write-Host "[1/3] Uploading setup_conda.sh to Bunya..."
$localScript = Join-Path $PSScriptRoot "setup_conda.sh"
if (-not (Test-Path $localScript)) {
    Write-Host "      ERROR: setup_conda.sh not found at $localScript"
    exit 1
}
scp -i "$SshKey" $localScript "${Target}:${RemoteDir}/scripts/"
Write-Host "      Uploaded!"

# Step 2: Try to auto-detect account string
Write-Host ""
Write-Host "[2/3] Auto-detecting SLURM account..."
$accountResult = ssh -i "$SshKey" "$Target" "groups 2>/dev/null | tr ' ' '\n' | grep '^a_'"
if ($LASTEXITCODE -eq 0 -and $accountResult) {
    $Account = ($accountResult -split '\n')[0].Trim()
    Write-Host "      Found: $Account"
} else {
    Write-Host "      Auto-detect failed (you may have no a_* groups yet)."
    Write-Host ""
    Write-Host "      Find it manually on Bunya after SSH:"
    Write-Host "        ssh -i $SshKey $Target"
    Write-Host "        groups"
    Write-Host ""
    Write-Host "      Look for a group starting with 'a_'. If none exists,"
    Write-Host "      contact rcc-support@uq.edu.au to request a project account."
    Write-Host ""
    Write-Host "      Then re-run with:"
    Write-Host "        .\setup_conda.ps1 -BunyaUser `"$BunyaUser`" -Account `"a_YOURACCOUNT`""
}

# Step 3: Print instructions
Write-Host ""
Write-Host "[3/3] How to build the conda environment on Bunya"
Write-Host "=============================================="
Write-Host ""
Write-Host "The environment MUST be built on a COMPUTE NODE (epyc3),"
Write-Host "NOT the login node. Login node processes will be killed."
Write-Host ""

if ($Account -ne "") {
    Write-Host ""
    Write-Host "Run these commands on Bunya:"
    Write-Host ""
    Write-Host "  ssh -i $SshKey $Target"
    Write-Host "  salloc --nodes=1 --ntasks-per-node=1 --cpus-per-task=4 --mem=20G --time=01:00:00 --partition=general --qos=debug --constraint=epyc3 --account=$Account srun --export=PATH,TERM,HOME,LANG --pty /bin/bash -l"
    Write-Host "  # Now on a compute node:"
    Write-Host "  cd $RemoteDir"
    Write-Host "  bash scripts/setup_conda.sh"
    Write-Host "  exit  # leave compute node"
} else {
    Write-Host ""
    Write-Host "First, find your SLURM account on Bunya:"
    Write-Host "  ssh -i $SshKey $Target"
    Write-Host "  groups"
    Write-Host ""
    Write-Host "Look for a group starting with 'a_' (e.g., a_uqjdoe1)."
    Write-Host "If none exists, contact rcc-support@uq.edu.au."
    Write-Host ""
    Write-Host "Then request a compute node (replace a_YOURACCOUNT):"
    Write-Host "  salloc --nodes=1 --ntasks-per-node=1 --cpus-per-task=4 --mem=20G --time=01:00:00 --partition=general --qos=debug --constraint=epyc3 --account=a_YOURACCOUNT srun --export=PATH,TERM,HOME,LANG --pty /bin/bash -l"
    Write-Host "  cd $RemoteDir"
    Write-Host "  bash scripts/setup_conda.sh"
    Write-Host "  exit"
}

Write-Host ""
Write-Host "Expected time: ~10-15 minutes (mostly package downloads)"
Write-Host ""
Write-Host "After setup, verify with:"
Write-Host "  ssh -i $SshKey $Target"
Write-Host "  salloc --nodes=1 --ntasks-per-node=1 --cpus-per-task=4 --mem=20G --time=00:30:00 --partition=general --qos=debug --constraint=epyc3 --account=$Account srun --export=PATH,TERM,HOME,LANG --pty /bin/bash -l"
Write-Host "  module load miniforge/26.1.0-0"
Write-Host "  source `$ROOTMINIFORGE/etc/profile.d/conda.sh"
Write-Host "  conda activate /scratch/user/$BunyaUser/conda/envs/deepseek_env"
Write-Host "  python --version"
Write-Host "  python -c 'import torch; print(torch.cuda.is_available())'"
Write-Host ""
Write-Host "=== DONE ==="
Write-Host ""
Write-Host "Reference: https://github.com/UQ-RCC/hpc-docs/blob/main/guides/conda-environment.md"
