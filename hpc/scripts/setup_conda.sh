#!/bin/bash
# =============================================================================
# setup_conda.sh — Create conda environment on Bunya compute node
#
# CRITICAL: This script MUST run on a COMPUTE NODE, not the login node.
# Submit via: salloc --partition=general --qos=debug --time=1:00:00 ...
#
# Sources:
#   - conda-environment.md: module load miniforge/26.1.0-0
#   - conda-environment.md: source $ROOTMINIFORGE/etc/profile.d/conda.sh
#   - conda-environment.md: NEVER add conda init to .bashrc
#   - conda-environment.md: Build on epyc3 for max portability
#   - conda-environment.md: Set envs_dirs to /scratch to avoid /home quota
# =============================================================================
set -euo pipefail

ENV_NAME="deepseek_env"
SCRATCH="/scratch/user/${USER}"
ENV_DIR="${SCRATCH}/conda/envs"
PKG_DIR="${SCRATCH}/conda/pkgs"

# Prefer the declared environment.yml (uploaded alongside this script) — it is
# the source of truth for the HPC environment.
ENV_YML="$(dirname "$0")/environment.yml"
USE_YML=0
if [ -f "$ENV_YML" ]; then USE_YML=1; fi

echo "=== Bunya Conda Environment Setup ==="
echo "Host: $(hostname)"
echo "Env:  $ENV_NAME"
echo "Path: $ENV_DIR/$ENV_NAME"
echo ""

# Step 1: Load miniforge (latest version per docs)
echo "[1/6] Loading miniforge module..."
module load miniforge/26.1.0-0
source "$ROOTMINIFORGE/etc/profile.d/conda.sh"
echo "      Loaded: miniforge/26.1.0-0"

# Step 2: Configure conda to use /scratch (NOT /home)
echo ""
echo "[2/6] Configuring conda to use scratch..."
mkdir -p "$ENV_DIR" "$PKG_DIR"
conda config --prepend envs_dirs "$ENV_DIR" 2>/dev/null || true
conda config --prepend pkgs_dirs "$PKG_DIR" 2>/dev/null || true
# Set env vars directly as fallback (works regardless of conda version)
export CONDA_ENVS_PATH="$ENV_DIR"
export CONDA_PKGS_DIRS="$PKG_DIR"
echo "      envs_dirs: $ENV_DIR"
echo "      pkgs_dirs: $PKG_DIR"
echo "      NOTE: /scratch purges after 90 days (since Nov 2025)."
echo "            Recreate env if needed or backup to /home periodically."

# Step 3: Create environment with all dependencies at once
echo ""
echo "[3/6] Creating conda environment (this may take 5-10 minutes)..."
if [ "$USE_YML" = "1" ]; then
    echo "      Found $ENV_YML — creating from file"
    conda env create --prefix "$ENV_DIR/$ENV_NAME" -f "$ENV_YML" -y 2>/dev/null \
        || conda env update --prefix "$ENV_DIR/$ENV_NAME" -f "$ENV_YML" -y
else
    conda create --prefix "$ENV_DIR/$ENV_NAME" \
        python=3.10 \
        -y
fi

# Step 4: Activate
echo ""
echo "[4/6] Activating environment..."
conda activate "$ENV_DIR/$ENV_NAME"

# Step 5: Install ALL packages via conda (prevents pip from overwriting PyTorch)
echo ""
echo "[5/6] Installing packages..."

# Prevent ~/.local Python packages from contaminating the environment
export PYTHONNOUSERSITE=1

if [ "$USE_YML" = "1" ]; then
    echo "      Packages installed from environment.yml — skipping explicit list"
else
    # Scientific stack + PyTorch + HF ecosystem — all at once so conda resolves deps correctly
    conda install -y \
        numpy \
        pandas \
        scipy \
        matplotlib \
        seaborn \
        scikit-learn \
        statsmodels \
        pytorch \
        pytorch-cuda=12.4 \
        torchvision \
        torchaudio \
        transformers \
        accelerate \
        peft \
        bitsandbytes \
        tokenizers \
        safetensors \
        -c pytorch -c nvidia -c conda-forge
fi

echo ""
echo "[6/6] Verifying installation..."
python -c "
import torch; print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    vram = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f'VRAM: {vram:.1f} GB')
import transformers; print(f'Transformers: {transformers.__version__}')
import peft; print(f'PEFT: {peft.__version__}')
import pandas; print(f'Pandas: {pandas.__version__}')
print('All imports successful!')
"

echo ""
echo "=== DONE ==="
echo "Environment: $ENV_DIR/$ENV_NAME"
echo ""
echo "To use in SLURM job:"
echo "  module load miniforge/26.1.0-0"
echo "  source \$ROOTMINIFORGE/etc/profile.d/conda.sh"
echo "  conda activate $ENV_DIR/$ENV_NAME"
echo ""
echo "References:"
echo "  https://github.com/UQ-RCC/hpc-docs/blob/main/guides/conda-environment.md"
echo "  https://github.com/UQ-RCC/hpc-docs/blob/main/guides/Bunya-User-Guide.md"
