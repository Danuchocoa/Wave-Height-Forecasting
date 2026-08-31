#!/bin/bash
# =============================================================================
# setup_ssh.sh — Generate SSH key for Bunya HPC access
#
# Sources:
#   - Bunya-User-Guide.md: "ssh username@bunya.rcc.uq.edu.au" (port 22)
#   - Bunya-User-Guide.md: Internal key: ssh-keygen -b 2048 -t rsa
#   - DUO MFA is automatic for UQ users (6-digit passcode)
# =============================================================================
set -euo pipefail

SSH_KEY="$HOME/.ssh/bunya_ed25519"
BUNYA_HOST="bunya.rcc.uq.edu.au"

echo "=== UQ RCC Bunya SSH Setup ==="
echo ""

# Step 1: Generate ED25519 key if not exists
if [ ! -f "$SSH_KEY" ]; then
    echo "[1/3] Generating ED25519 SSH key..."
    ssh-keygen -t ed25519 -f "$SSH_KEY" -N "" -C "bunya-hpc-$(date +%Y)"
    echo "      Key created: $SSH_KEY"
    echo "      Public key:  ${SSH_KEY}.pub"
else
    echo "[1/3] SSH key already exists: $SSH_KEY"
fi

# Step 2: Copy to Bunya
echo ""
echo "[2/3] Copying public key to Bunya..."
echo "      Running: ssh-copy-id -i ${SSH_KEY}.pub USERNAME@${BUNYA_HOST}"
echo ""
echo "      Replace USERNAME with your UQ username (e.g., uqjdoe1)."
echo ""
echo "      When prompted:"
echo "        - First: your UQ password"
echo "        - Then: DUO MFA (6-digit passcode, no spaces)"
echo ""
echo "      After successful copy, test with:"
echo "        ssh -i $SSH_KEY USERNAME@${BUNYA_HOST}"

# Step 3: SSH config suggestion
echo ""
echo "[3/3] Add this to ~/.ssh/config for convenience:"
echo ""
echo "Host bunya"
echo "    HostName ${BUNYA_HOST}"
echo "    User YOUR_USERNAME"
echo "    IdentityFile ${SSH_KEY}"
echo "    Port 22"
echo "    ServerAliveInterval 60"
echo "    ServerAliveCountMax 5"
echo ""
echo "Then connect with: ssh bunya"
echo ""
echo "=== DONE ==="
echo "Reference: https://github.com/UQ-RCC/hpc-docs/blob/main/guides/Bunya-User-Guide.md"
