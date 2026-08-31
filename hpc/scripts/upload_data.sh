#!/bin/bash
# =============================================================================
# upload_data.sh — Upload cleaned dataset to Bunya HPC scratch
#
# Sources:
#   - Bunya-User-Guide.md: Jobs MUST run from /scratch/user/$USER
#   - Bunya-User-Guide.md: /scratch has quotas, check with rquota
#   - conda-environment.md: /scratch purge after 90 days (Nov 2025)
# =============================================================================
set -euo pipefail

# === CONFIGURE THESE ===
BUNYA_USER="${BUNYA_USER:-}"           # e.g., uqjdoe1 — set via: export BUNYA_USER=uqjdoe1
BUNYA_HOST="bunya.rcc.uq.edu.au"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/bunya_ed25519}"

# Local files to upload
LOCAL_CSV="../../cleaned_data_merged.csv"
LOCAL_NOTEBOOKS="../../*.ipynb"

# Remote scratch path
REMOTE_SCRATCH="/scratch/user/${BUNYA_USER}/imos_wave"
# ==========================

if [ -z "$BUNYA_USER" ]; then
    echo "ERROR: Set BUNYA_USER environment variable first."
    echo "       export BUNYA_USER=your_uq_username"
    exit 1
fi

echo "=== Upload Data to Bunya HPC ==="
echo "User:   $BUNYA_USER"
echo "Remote: $REMOTE_SCRATCH"
echo ""

# Step 1: Create remote directory
echo "[1/3] Creating remote scratch directory..."
ssh -i "$SSH_KEY" "${BUNYA_USER}@${BUNYA_HOST}" "mkdir -p $REMOTE_SCRATCH"
echo "      Created: $REMOTE_SCRATCH"

# Step 2: Upload cleaned dataset
echo ""
echo "[2/3] Uploading cleaned_data_merged.csv..."
if [ -f "$LOCAL_CSV" ]; then
    rsync -avzP -e "ssh -i $SSH_KEY" \
        "$LOCAL_CSV" \
        "${BUNYA_USER}@${BUNYA_HOST}:${REMOTE_SCRATCH}/"
    echo "      Uploaded: $(basename $LOCAL_CSV)"
else
    echo "      WARNING: $LOCAL_CSV not found!"
    echo "      Place the CSV next to HpcProject/ and try again."
fi

# Step 3: Upload pipeline scripts
echo ""
echo "[3/3] Uploading pipeline source code..."
rsync -avzP -e "ssh -i $SSH_KEY" \
    --include="run_pipeline.py" \
    --include="*.py" \
    --exclude="*" \
    "../src/" \
    "${BUNYA_USER}@${BUNYA_HOST}:${REMOTE_SCRATCH}/src/"

echo ""
echo "=== DONE ==="
echo "Verify on Bunya:"
echo "  ssh -i $SSH_KEY ${BUNYA_USER}@${BUNYA_HOST}"
echo "  ls -lh ${REMOTE_SCRATCH}/"
echo ""
echo "Storage check:"
echo "  ssh -i $SSH_KEY ${BUNYA_USER}@${BUNYA_HOST} rquota"
