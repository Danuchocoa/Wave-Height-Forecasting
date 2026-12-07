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
echo "[1/4] Creating remote scratch directory..."
ssh -i "$SSH_KEY" "${BUNYA_USER}@${BUNYA_HOST}" \
    "mkdir -p $REMOTE_SCRATCH/logs $REMOTE_SCRATCH/outputs $REMOTE_SCRATCH/checkpoints $REMOTE_SCRATCH/src $REMOTE_SCRATCH/scripts"
echo "      Created: $REMOTE_SCRATCH"

# Step 2: Upload cleaned dataset
echo ""
echo "[2/4] Uploading cleaned_data_merged.csv..."
if [ -f "$LOCAL_CSV" ]; then
    rsync -avzP -e "ssh -i $SSH_KEY" \
        "$LOCAL_CSV" \
        "${BUNYA_USER}@${BUNYA_HOST}:${REMOTE_SCRATCH}/"
    echo "      Uploaded: $(basename $LOCAL_CSV)"
else
    echo "      WARNING: $LOCAL_CSV not found!"
    echo "      Generate it with:  python scripts/export_for_hpc.py"
fi

# Step 3: Upload pipeline source
echo ""
echo "[3/4] Uploading pipeline source code..."
# O4: --delete removes remote files that no longer exist locally (no stale code)
rsync -avzP --delete -e "ssh -i $SSH_KEY" \
    --include="run_pipeline.py" \
    --include="run_experiments.py" \
    --include="training_logger.py" \
    --include="moorings.py" \
    --include="models/" \
    --include="models/**.py" \
    --include="*.py" \
    --exclude="*" \
    "../src/" \
    "${BUNYA_USER}@${BUNYA_HOST}:${REMOTE_SCRATCH}/src/"

# Step 4: Upload job scripts (slurm, tests, conda setup, environment.yml, profiler)
echo ""
echo "[4/5] Uploading job scripts..."
rsync -avzP --delete -e "ssh -i $SSH_KEY" \
    --include="run_job.slurm" \
    --include="env_check.py" \
    --include="smoke_test.py" \
    --include="extended_test.py" \
    --include="Pipeline_libraries_test.py" \
    --include="verify_matrix.py" \
    --include="probe_models.py" \
    --include="setup_conda.sh" \
    --include="profile_bg.py" \
    --exclude="*" \
    "../scripts/" \
    "${BUNYA_USER}@${BUNYA_HOST}:${REMOTE_SCRATCH}/scripts/"

if [ -f "../environment.yml" ]; then
    rsync -avzP -e "ssh -i $SSH_KEY" \
        "../environment.yml" \
        "${BUNYA_USER}@${BUNYA_HOST}:${REMOTE_SCRATCH}/scripts/"
else
    echo "      WARNING: ../environment.yml not found!"
fi

# Step 5: Upload the reporting system (hpc/reporting, config, requirements)
echo ""
echo "[5/5] Uploading reporting system..."
ssh -i "$SSH_KEY" "${BUNYA_USER}@${BUNYA_HOST}" \
    "mkdir -p $REMOTE_SCRATCH/hpc/reporting $REMOTE_SCRATCH/config"

rsync -avzP --delete -e "ssh -i $SSH_KEY" \
    "../reporting/" \
    "${BUNYA_USER}@${BUNYA_HOST}:${REMOTE_SCRATCH}/hpc/reporting/"

rsync -avzP -e "ssh -i $SSH_KEY" \
    "../__init__.py" \
    "${BUNYA_USER}@${BUNYA_HOST}:${REMOTE_SCRATCH}/hpc/"

for f in "../../config/report_config.yaml" "../../config/report_config_hpc.yaml" "../../config/experiments.yaml"; do
    if [ -f "$f" ]; then
        rsync -avzP -e "ssh -i $SSH_KEY" \
            "$f" \
            "${BUNYA_USER}@${BUNYA_HOST}:${REMOTE_SCRATCH}/config/"
    fi
done
if [ -f "../../requirements-report.txt" ]; then
    rsync -avzP -e "ssh -i $SSH_KEY" \
        "../../requirements-report.txt" \
        "${BUNYA_USER}@${BUNYA_HOST}:${REMOTE_SCRATCH}/scripts/"
fi

# Step 6: Upload HF token to remote HOME (optional; never stored in scratch)
echo ""
echo "[6/6] Uploading HF token to remote HOME..."
if [ -f "$HOME/.hf_token" ]; then
    scp -i "$SSH_KEY" "$HOME/.hf_token" "${BUNYA_USER}@${BUNYA_HOST}:.hf_token"
    ssh -i "$SSH_KEY" "${BUNYA_USER}@${BUNYA_HOST}" "chmod 600 ~/.hf_token && echo TOKEN_INSTALLED"
else
    echo "      No local token at $HOME/.hf_token - create it once (paste token, save) and re-run"
fi

echo ""
echo "=== DONE ==="
echo "Verify on Bunya:"
echo "  ssh -i $SSH_KEY ${BUNYA_USER}@${BUNYA_HOST}"
echo "  ls -lh ${REMOTE_SCRATCH}/"
echo ""
echo "Storage check:"
echo "  ssh -i $SSH_KEY ${BUNYA_USER}@${BUNYA_HOST} rquota"
