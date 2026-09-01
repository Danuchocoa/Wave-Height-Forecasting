#!/bin/bash --login
# =============================================================================
# run_job.slurm — FINAL RUN for the research paper on Bunya HPC
#
# This job is self-contained on a fresh account:
#   1. builds the conda env (deepseek_env) from environment.yml if missing
#   2. installs the small reporting extras (pyyaml/psutil/networkx/Pillow)
#   3. runs the full pre-flight ladder (env_check -> smoke_test -> extended_test)
#   4. trains on the WHOLE dataset, ALL models (Persistence/FPT/GBR/Llama QLoRA)
#   5. runs predict mode (GBR) for the paper's forecast exports
#   6. generates the complete research report (PNG 300 DPI + LaTeX sources)
#
# Submit with:  sbatch scripts/run_job.slurm
# Monitor with: squeue --me ; tail -f logs/slurm-JOBID.out
# =============================================================================

# Fail fast on ANY setup/check error — never train in a broken environment.
set -euo pipefail

# === SLURM DIRECTIVES ========================================================
#SBATCH --job-name=imos_final
#SBATCH --output=/scratch/user/%u/imos_wave/logs/slurm-%j.out
#SBATCH --error=/scratch/user/%u/imos_wave/logs/slurm-%j.err
#SBATCH --partition=gpu_cuda
#SBATCH --qos=gpu
#SBATCH --gres=gpu:h100:1          # the pipeline is single-GPU by design
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=500G
#SBATCH --time=7-00:00:00          # full Llama run + checks + report
#SBATCH --account=mohamadrezachalakqazani   # <<< verify: groups | tr ' ' '\n' | grep '^a_'
#SBATCH --requeue                  # safe: atomic checkpoints + resume support
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=meloukaa.aadem@gmail.com

# === JOB SETUP ===============================================================
SCRATCH_IMOS="/scratch/user/${USER}/imos_wave"
export SCRATCH_IMOS
mkdir -p "$SCRATCH_IMOS/logs" "$SCRATCH_IMOS/outputs" "$SCRATCH_IMOS/checkpoints" "$SCRATCH_IMOS/reports"
cd "$SCRATCH_IMOS"

echo "============================================"
echo "IMOS FINAL RUN — full dataset, all models"
echo "============================================"
echo "Job ID: $SLURM_JOB_ID | Node: $(hostname) | $(date)"

# === [1/6] ENVIRONMENT BOOTSTRAP ============================================
echo ""
echo "[1/6] Environment bootstrap..."
# NEVER conda init / no conda in .bashrc (HPC_GUIDE) — load miniforge explicitly
module load miniforge/26.1.0-0
source "$ROOTMINIFORGE/etc/profile.d/conda.sh"
source ~/.bashrc

if ! conda env list | grep -q "deepseek_env"; then
    echo "      deepseek_env not found — building it from environment.yml (5-10 min)..."
    bash scripts/setup_conda.sh
fi
conda activate deepseek_env

# Reporting extras only (tiny, pinned, idempotent). The scientific stack
# (PyTorch CUDA 12.4 + HF ecosystem) ALWAYS comes from environment.yml above —
# pip must not touch it.
pip install --quiet "pyyaml>=6.0" "psutil>=5.9" "networkx>=3.0" "Pillow>=9.0"

# Assert the full stack is importable before doing anything else
python -c "import torch, numpy, pandas, sklearn, statsmodels, yaml, psutil, networkx, PIL; print('      env imports: OK')"
echo "      Python: $(python --version)"
echo "      PyTorch: $(python -c 'import torch; print(torch.__version__)')"
python -c 'import torch; print(f"      GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB)")'

# === [2/6] ENVIRONMENT VARIABLES ============================================
echo ""
echo "[2/6] Environment variables..."
export CUDA_LAUNCH_BLOCKING=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME="$SCRATCH_IMOS/.cache/huggingface"
export TMPDIR="$SCRATCH_IMOS/tmp"
mkdir -p "$HF_HOME" "$TMPDIR"
# Token hardcoded per owner request (see docs/AI_AGENT_HPC_RUNBOOK.md §0).
export HF_TOKEN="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"

echo "      Verifying HF token..."
python -c "
from huggingface_hub import HfApi
try:
    HfApi().whoami(token='$HF_TOKEN')
    print('      HF token: [OK]')
except Exception as e:
    print(f'      HF token: [FAIL] {e} — Llama will be SKIPPED by the pipeline')
" 2>&1 || true

# === [3/6] PRE-FLIGHT CHECKS =================================================
echo ""
echo "[3/6] Pre-flight checks (any failure stops the job)..."
python scripts/env_check.py
python scripts/smoke_test.py
python scripts/extended_test.py
echo "      All pre-flight checks PASSED."

# === [4/6] FINAL TRAINING RUN — FULL DATASET, ALL MODELS =====================
echo ""
echo "[4/6] FINAL TRAINING — whole dataset, all models..."
# Background resource sampler for the report's HPC section
nohup python scripts/profile_bg.py --out "$SCRATCH_IMOS/outputs/profiler.jsonl" \
    --interval 2 > /dev/null 2>&1 &
PROFILER_PID=$!

srun python src/run_pipeline.py \
    --input "$SCRATCH_IMOS/cleaned_data_merged.csv" \
    --output "$SCRATCH_IMOS/outputs" \
    --checkpoint_dir "$SCRATCH_IMOS/checkpoints" \
    --model all \
    --epochs 80 \
    --batch_size 128 \
    --llama_batch_size 4

TRAIN_EXIT=$?
kill "$PROFILER_PID" 2>/dev/null || true
echo "      Training exit code: $TRAIN_EXIT"

# === [5/6] PREDICT MODE (GBR forecasts for the paper) ========================
echo ""
echo "[5/6] Predict mode (GBR)..."
srun python src/run_pipeline.py \
    --mode predict \
    --model gbr \
    --input "$SCRATCH_IMOS/cleaned_data_merged.csv" \
    --output "$SCRATCH_IMOS/outputs" \
    --checkpoint_dir "$SCRATCH_IMOS/checkpoints"
PREDICT_EXIT=$?
echo "      Predict exit code: $PREDICT_EXIT"

# === [6/6] REPORT GENERATION =================================================
echo ""
echo "[6/6] Generating the research report (PNG 300 DPI + LaTeX sources)..."
python -m hpc.reporting.generate_report --config config/report_config_hpc.yaml
REPORT_EXIT=$?
echo "      Report exit code: $REPORT_EXIT"

# === FINAL REPORT ============================================================
echo ""
echo "============================================"
echo "Training: $TRAIN_EXIT | Predict: $PREDICT_EXIT | Report: $REPORT_EXIT"
echo "Outputs:"
ls -lh "$SCRATCH_IMOS/outputs/" 2>/dev/null || true
ls "$SCRATCH_IMOS/reports/" 2>/dev/null | head -20 || true
echo "JOB COMPLETE — $(date)"
echo "============================================"
exit $TRAIN_EXIT
