# =============================================================================
# setup_ssh.ps1 — Generate SSH key for Bunya HPC (Windows PowerShell)
#
# Run from PowerShell:
#   Set-ExecutionPolicy -Scope CurrentUser RemoteSigned  (first time only)
#   .\scripts\setup_ssh.ps1
#
# Sources (UQ RCC hpc-docs):
#   - Bunya-User-Guide.md: ssh username@bunya.rcc.uq.edu.au (port 22)
#   - Bunya-User-Guide.md: DUO MFA is automatic (6-digit passcode)
# =============================================================================
$ErrorActionPreference = "Stop"

$BUNYA_HOST = "bunya.rcc.uq.edu.au"
$SSH_DIR = "$env:USERPROFILE\.ssh"
$SSH_KEY = "$SSH_DIR\bunya_ed25519"

Write-Host "=== UQ RCC Bunya SSH Setup (Windows) ==="
Write-Host ""

# Ensure .ssh directory exists
if (-not (Test-Path $SSH_DIR)) {
    New-Item -ItemType Directory -Path $SSH_DIR | Out-Null
    Write-Host "Created: $SSH_DIR"
}

# Step 1: Generate ED25519 key
if (-not (Test-Path $SSH_KEY)) {
    Write-Host "[1/4] Generating ED25519 SSH key..."
    ssh-keygen -t ed25519 -f $SSH_KEY -N '""' -C "bunya-hpc-$(Get-Date -Format yyyy)"
    Write-Host "      Key created: $SSH_KEY"
    Write-Host "      Public key:  ${SSH_KEY}.pub"
} else {
    Write-Host "[1/4] SSH key already exists: $SSH_KEY"
}

# Step 2: Display public key for manual copy
Write-Host ""
Write-Host "[2/4] Your public key (copy this to Bunya):"
Write-Host "----------------------------------------"
Get-Content "${SSH_KEY}.pub"
Write-Host "----------------------------------------"

# Step 3: Instructions for copying to Bunya
Write-Host ""
Write-Host "[3/4] To copy the key to Bunya, you have two options:"
Write-Host ""
Write-Host "  Option A: Manual (recommended, works always):"
Write-Host "    1. SSH into Bunya: ssh USERNAME@$BUNYA_HOST"
Write-Host "    2. Once logged in, run:"
Write-Host "       mkdir -p ~/.ssh"
Write-Host "       echo 'PASTE-YOUR-KEY-HERE' >> ~/.ssh/authorized_keys"
Write-Host "       chmod 600 ~/.ssh/authorized_keys"
Write-Host ""
Write-Host "  Option B: One-liner from PowerShell:"
Write-Host '    type $env:USERPROFILE\.ssh\bunya_ed25519.pub | ssh USERNAME@bunya.rcc.uq.edu.au "mkdir -p ~/.ssh && cat >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys"'
Write-Host ""

# Step 4: SSH config
Write-Host "[4/4] For convenience, add this to $SSH_DIR\config:"
Write-Host ""
Write-Host "Host bunya"
Write-Host "    HostName $BUNYA_HOST"
Write-Host "    User YOUR_USERNAME"
Write-Host "    IdentityFile $SSH_KEY"
Write-Host "    Port 22"
Write-Host "    ServerAliveInterval 60"
Write-Host ""
Write-Host "Then connect with: ssh bunya"
Write-Host ""
Write-Host "=== DONE ==="
Write-Host "Reference: https://github.com/UQ-RCC/hpc-docs/blob/main/guides/Bunya-User-Guide.md"
