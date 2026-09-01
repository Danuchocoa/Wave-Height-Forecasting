#!/bin/bash --login
# =============================================================================
# run_job.slurm — Submit WHTH prediction pipeline on Bunya HPC
#
# Submit with: sbatch scripts/run_job.slurm
# Monitor with: squeue --me
# Cancel with:  scancel JOBID
#
# Sources (all from Bunya-User-Guide.md):
#   - Partition gpu_cuda: H100 PCIE (3×80GB), L40s (3×48GB)
#   - QoS gpu: 1 week walltime, 256 CPUs, 2T mem, 4 GPUs max
#   - --account=a_... (find yours with: groups)
#   - --constraint=epyc3 for maximum CPU compatibility
#   - Jobs MUST run from /scratch/user/$USER
#
# GPU NOTES (P2: the pipeline is SINGLE-GPU — device_map={"":0}, one process.
# Request exactly 1 GPU; the node-local GPU counts below are cluster facts):
#   - H100 PCIE nodes have 3 × 80GB; the job uses 1 → --gres=gpu:h100:1
#   - L40s: 3 × 48GB per node → --gres=gpu:l40s:1
#   - A100: 3 or 2 × 80GB → --gres=gpu:a100:1
#   - H100 SXM5: requires QoS=sxm (approved users only) → --gres=gpu:h100:1
# =============================================================================

# R4: fail fast on any setup error instead of running under the wrong Python
set -euo pipefail

# === SLURM DIRECTIVES ===
#SBATCH --job-name=whth_predict
#SBATCH --output=/scratch/user/%u/imos_wave/logs/slurm-%j.out
#SBATCH --error=/scratch/user/%u/imos_wave/logs/slurm-%j.err
#SBATCH --partition=gpu_cuda
#SBATCH --qos=gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=500G
#SBATCH --time=4-00:00:00
# S2: replace with YOUR account string (find with: groups | tr ' ' '\n' | grep '^a_')
#SBATCH --account=CHANGE_ME
# O3: requeue on preemption (safe: checkpoints are atomic and resume-capable)
#SBATCH --requeue
# Failure notifications — uncomment and set your email:
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=your.email@uq.edu.au

# === JOB SETUP ===
echo "============================================"
echo "IMOS WHTH Prediction Pipeline"
echo "============================================"
echo "Job ID:      $SLURM_JOB_ID"
echo "Node:        $(hostname)"
echo "Partition:   $SLURM_JOB_PARTITION"
echo "GPUs:        $SLURM_GPUS_ON_NODE"
echo "Start:       $(date)"
echo "============================================"

# Create log directory
mkdir -p "/scratch/user/${USER}/imos_wave/logs"
mkdir -p "/scratch/user/${USER}/imos_wave/outputs"
mkdir -p "/scratch/user/${USER}/imos_wave/checkpoints"

# === LOAD CONDA ENVIRONMENT ===
echo ""
echo "[1/4] Loading conda environment..."
# Per HPC_GUIDE: NEVER conda init / no conda in .bashrc — load miniforge explicitly
module load miniforge/26.1.0-0
source "$ROOTMINIFORGE/etc/profile.d/conda.sh"
source ~/.bashrc
conda activate deepseek_env

# R4: the environment is built once by setup_conda.sh from hpc/environment.yml —
# NO in-job pip install (silent version drift). Assert the stack is importable
# and fail fast (set -e) if the activation picked up the wrong Python.
python -c "import torch, numpy, pandas, sklearn; print('      env imports: OK')"

echo "      Python: $(which python)"
echo "      Python version: $(python --version)"
echo "      Pandas: $(python -c 'import pandas; print(pandas.__version__)')"
echo "      PyTorch: $(python -c 'import torch; print(torch.__version__)')"
echo "      CUDA: $(python -c 'import torch; print(torch.cuda.is_available())')"
python -c 'import torch; print(f"      GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB)")' 2>/dev/null || true

# === SET ENVIRONMENT VARIABLES ===
export CUDA_LAUNCH_BLOCKING=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME="/scratch/user/${USER}/imos_wave/.cache/huggingface"
export TMPDIR="/scratch/user/${USER}/imos_wave/tmp"
mkdir -p "$HF_HOME" "$TMPDIR"

# HF token: NEVER on a command line (visible via ps/sacct). Set the HF_TOKEN
# env var before sbatch; run_pipeline.py reads it from the environment.
# Note: an env var set with `export` is visible to processes in the job, not
# to other users — the command line of srun IS visible to anyone on the node.
if [ -n "${HF_TOKEN:-}" ]; then
    echo "      Verifying HF token..."
    python -c "
from huggingface_hub import HfApi
api = HfApi()
try:
    api.whoami(token='$HF_TOKEN')
    print('      HF token: [OK]')
except Exception as e:
    print(f'      HF token: [FAIL] {e}')
    print('      Llama-3.1-8B will be SKIPPED')
" 2>&1
else
    echo "      HF_TOKEN not set — Llama-3.1-8B will be SKIPPED"
fi

# === RUN PIPELINE ===
echo ""
echo "[2/4] Running WHTH prediction pipeline..."
cd "/scratch/user/${USER}/imos_wave"

srun python src/run_pipeline.py \
    --input "/scratch/user/${USER}/imos_wave/cleaned_data_merged.csv" \
    --output "/scratch/user/${USER}/imos_wave/outputs" \
    --checkpoint_dir "/scratch/user/${USER}/imos_wave/checkpoints" \
    --model all \
    --epochs 80 \
    --batch_size 128 \
    --llama_batch_size 4

# Predict-only job (after training completes) — swap the srun above for this:
# srun python src/run_pipeline.py \
#     --mode predict \
#     --input "/scratch/user/${USER}/imos_wave/cleaned_data_merged.csv" \
#     --output "/scratch/user/${USER}/imos_wave/outputs" \
#     --checkpoint_dir "/scratch/user/${USER}/imos_wave/checkpoints" \
#     --model gbr

# Single-station regime (reproduces the original single-station pipeline):
# add:  --station "-19.3 147.62 28"

PIPELINE_EXIT=$?

# === FINAL REPORT ===
echo ""
echo "[3/4] Pipeline exit code: $PIPELINE_EXIT"
echo "[4/4] Job finished: $(date)"

# List outputs
echo ""
echo "Outputs:"
ls -lh "/scratch/user/${USER}/imos_wave/outputs/" 2>/dev/null || echo "  (none)"

echo ""
echo "============================================"
echo "JOB COMPLETE"
echo "============================================"
exit $PIPELINE_EXIT
