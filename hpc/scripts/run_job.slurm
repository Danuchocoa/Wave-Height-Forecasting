#!/bin/bash --login
# =============================================================================
# run_job.slurm — multi-model fine-tuning matrix (6 models x 3 hp = 18 runs)
# =============================================================================
#
# Complete end-to-end execution:
#   1. Environment bootstrap / validation
#   2. Pre-flight environment check
#   3. Smoke test
#   4. Extended test
#   5. Fine-tune the 18-run matrix (src/run_experiments.py +
#      config/experiments.yaml; TimesFM 3.0, Chronos-2, Moirai-2.0-R-small,
#      Qwen3-8B, Llama-3.1-8B-Instruct, Llama-3.2-3B-Instruct)
#   6. Post-training summary (verify_matrix.py + leaderboard CSV)
#
# Requeue-safe: every run checkpoints atomically; the driver skips completed
# runs and resumes interrupted ones; runs that cannot fit the remaining
# walltime are marked skipped_deadline and re-scheduled on the next job.
#
# Bunya HPC resources (scale to N GPUs by changing --gres=gpu:h100:N - the
# driver auto-detects the count via torch.cuda.device_count()):
#   GPU: 1x NVIDIA H100 PCIe (80 GB). Chosen after 2026-09-25 inspection:
#        gpu_cuda queue was empty and H100 nodes were schedulable (the old
#        maintenance hold had ended). Fallback if H100 pends: a100:1.
#   CPU: 16 cores
#   RAM: 100 GB
#   Time: 4 days
#
# =============================================================================

#SBATCH --job-name=whth_predict
#SBATCH --output=/scratch/user/%u/imos_wave/logs/slurm-%j.out
#SBATCH --error=/scratch/user/%u/imos_wave/logs/slurm-%j.err

#SBATCH --partition=gpu_cuda
#SBATCH --qos=gpu
#SBATCH --gres=gpu:h100:1

#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=4-00:00:00

#SBATCH --account=a_jcu_hpc
#SBATCH --export=ALL

#SBATCH --requeue
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=meloukaa.aadem@gmail.com


# =============================================================================
# Strict shell settings
# =============================================================================

set -euo pipefail


# =============================================================================
# Basic job information
# =============================================================================

echo "======================================================================"
echo "WHTH PREDICTION PIPELINE - BUNYA HPC"
echo "======================================================================"
echo "Job ID        : ${SLURM_JOB_ID:-N/A}"
echo "Job Name      : ${SLURM_JOB_NAME:-N/A}"
echo "Node          : ${SLURMD_NODENAME:-N/A}"
echo "Account       : ${SLURM_JOB_ACCOUNT:-N/A}"
echo "Partition     : ${SLURM_JOB_PARTITION:-N/A}"
echo "Start time    : $(date)"
echo "Working dir   : $(pwd)"
echo "======================================================================"

echo
echo "SLURM RESOURCE CONFIGURATION"
echo "----------------------------------------------------------------------"
echo "CPUs          : ${SLURM_CPUS_PER_TASK:-N/A}"
echo "Memory        : 100G"
echo "GPU           : ${SLURM_JOB_GRES:-N/A} (see nvidia-smi below)"
echo "Time limit    : 4 days"
echo "======================================================================"


# =============================================================================
# Paths
# =============================================================================

PROJECT_DIR="/scratch/user/${USER}/imos_wave"

INPUT_FILE="${PROJECT_DIR}/cleaned_data_merged.csv"
OUTPUT_DIR="${PROJECT_DIR}/outputs"
CHECKPOINT_DIR="${PROJECT_DIR}/checkpoints"
LOG_DIR="${PROJECT_DIR}/logs"
TMP_DIR="${PROJECT_DIR}/tmp"
HF_CACHE_DIR="${PROJECT_DIR}/.cache/huggingface"


# =============================================================================
# Create required directories
# =============================================================================

mkdir -p "${OUTPUT_DIR}"
mkdir -p "${CHECKPOINT_DIR}"
mkdir -p "${LOG_DIR}"
mkdir -p "${TMP_DIR}"
mkdir -p "${HF_CACHE_DIR}"


# =============================================================================
# Move to project directory
# =============================================================================

cd "${PROJECT_DIR}"

echo
echo "PROJECT"
echo "----------------------------------------------------------------------"
echo "Project directory : ${PROJECT_DIR}"
echo "Input file        : ${INPUT_FILE}"
echo "Output directory  : ${OUTPUT_DIR}"
echo "Checkpoint dir    : ${CHECKPOINT_DIR}"
echo "======================================================================"


# =============================================================================
# Environment bootstrap
# =============================================================================

echo
echo "======================================================================"
echo "ENVIRONMENT BOOTSTRAP"
echo "======================================================================"

source ~/.bashrc


# -----------------------------------------------------------------------------
# Locate conda
# -----------------------------------------------------------------------------

if command -v conda >/dev/null 2>&1; then
    echo "Conda found: $(command -v conda)"
else
    echo "Conda not found in PATH."
fi


# -----------------------------------------------------------------------------
# Locate Miniforge if necessary
# -----------------------------------------------------------------------------

MINIFORGE_DIR="${HOME}/miniforge3"

if [[ ! -d "${MINIFORGE_DIR}" ]]; then
    echo "Miniforge installation not found at ${MINIFORGE_DIR}."

    if [[ -f "${HOME}/Miniforge3/bin/conda" ]]; then
        MINIFORGE_DIR="${HOME}/Miniforge3"
    fi
fi


# -----------------------------------------------------------------------------
# Initialize conda
# -----------------------------------------------------------------------------

if [[ -f "${MINIFORGE_DIR}/etc/profile.d/conda.sh" ]]; then
    source "${MINIFORGE_DIR}/etc/profile.d/conda.sh"
fi


# =============================================================================
# Create / activate environment
# =============================================================================

ENV_NAME="deepseek_env"

echo
echo "Conda environment: ${ENV_NAME}"

if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
    echo "Creating environment ${ENV_NAME}..."

    conda create -y \
        -n "${ENV_NAME}" \
        python=3.11
fi

conda activate "${ENV_NAME}"

echo "Active environment:"
echo "  ${CONDA_PREFIX}"

echo "Python:"
python --version

echo "Pip:"
python -m pip --version


# =============================================================================
# Python dependencies — VERIFY-ONLY + install missing model extras
# =============================================================================
#
# The core stack (torch/torchvision/transformers/peft/bitsandbytes/accelerate)
# is PRE-VERIFIED by scripts/env_check.py on the login node — it is NEVER
# reinstalled here: an unpinned reinstall silently upgrades/downgrades the
# conda env mid-project (a previous job run left torch 2.4.1 vs torchvision
# 0.20.1, breaking every import chain). Only the multi-model extras that are
# actually missing get installed, pinned to the versions the trainers were
# written against.

echo
echo "======================================================================"
echo "PYTHON DEPENDENCIES (verify + install missing extras)"
echo "======================================================================"

python - <<'PY'
import subprocess, sys

def has_chronos():
    try:
        import chronos
        from chronos import Chronos2Pipeline  # noqa: F401
        return True
    except Exception:
        return False

def has_timesfm():
    try:
        import timesfm
        from timesfm import TimesFM3Torch  # noqa: F401
        return True
    except Exception:
        return False

EXTRAS = [
    ("uni2ts",              "uni2ts==2.0.0",               lambda: __import__("uni2ts")),
    ("timesfm",             "timesfm==3.0.2",              has_timesfm),
    ("chronos-forecasting", "chronos-forecasting==2.3.2",  has_chronos),
    ("einops",              "einops",                      lambda: __import__("einops")),
    ("protobuf",            "protobuf",                    lambda: __import__("protobuf")),
    ("pynvml",              "pynvml",                      lambda: __import__("pynvml")),
]
missing = []
for label, pkg, present in EXTRAS:
    try:
        ok = bool(present())
    except Exception:
        ok = False
    if ok:
        print(f"[extras] OK       {label}")
    else:
        print(f"[extras] MISSING  {label} - installing {pkg}")
        missing.append(pkg)
for pkg in missing:
    r = subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", pkg])
    if r.returncode != 0:
        print(f"WARNING: install FAILED for {pkg} - its model runs will fail "
              f"fast with fix instructions")
print("[extras] done")
PY

echo
echo "======================================================================"
echo "ENV SANITY (torch/torchvision alignment - hard fail)"
echo "======================================================================"

python - <<'PY'
import sys
fails = []
t = None
try:
    import torch
    t = torch.__version__.split("+")[0]
    if not (t.startswith("2.4") or t.startswith("2.5")):
        fails.append(f"torch {torch.__version__} (need 2.4.x or 2.5.x)")
    if not getattr(torch, "version", None) or not torch.version.cuda:
        fails.append("torch has no CUDA support (CPU build installed)")
except Exception as e:
    fails.append(f"torch import failed: {type(e).__name__}")
try:
    import torchvision
    tv = torchvision.__version__.split("+")[0]
    if t is not None:
        # official pairing: torchvision 0.19.x <-> torch 2.4.x, 0.20.x <-> 2.5.x
        want = "0.19" if t.startswith("2.4") else "0.20"
        if not tv.startswith(want):
            fails.append(f"torchvision {tv} does not match torch {t} (need {want}.x)")
except Exception as e:
    fails.append(f"torchvision import failed: {type(e).__name__}")
for mod in ("peft", "transformers", "bitsandbytes", "accelerate", "safetensors"):
    try:
        __import__(mod)
    except Exception as e:
        fails.append(f"{mod}: {type(e).__name__}")
if fails:
    print("FATAL: environment mismatch - " + "; ".join(fails))
    print("Repair on the login node:")
    print("  conda activate deepseek_env")
    print("  pip install \"torchvision==0.19.1+cu121\" --index-url https://download.pytorch.org/whl/cu121   # if torch is 2.4.x")
    print("  (if torch is 2.5.x: pip install \"torchvision==0.20.1+cu121\" --index-url https://download.pytorch.org/whl/cu121)")
    print("  (conda alternative: conda install -n deepseek_env pytorch==2.5.1 torchvision==0.20.1 pytorch-cuda=12.1 -c pytorch -c nvidia -y)")
    sys.exit(1)
print(f"env sanity OK: torch {torch.__version__} / torchvision {torchvision.__version__} / cuda {torch.version.cuda}")
PY


# =============================================================================
# GPU environment
# =============================================================================

echo
echo "======================================================================"
echo "GPU INFORMATION"
echo "======================================================================"

nvidia-smi || true

echo
echo "PyTorch CUDA check:"

python - <<'PY'
import torch

print("PyTorch version :", torch.__version__)
print("CUDA available  :", torch.cuda.is_available())

if torch.cuda.is_available():
    print("CUDA version    :", torch.version.cuda)
    print("GPU count       :", torch.cuda.device_count())

    for i in range(torch.cuda.device_count()):
        print(f"GPU {i}           :", torch.cuda.get_device_name(i))
        props = torch.cuda.get_device_properties(i)
        print(f"GPU {i} memory    :", round(props.total_memory / 1024**3, 2), "GB")
PY


# =============================================================================
# Environment variables
# =============================================================================

echo
echo "======================================================================"
echo "ENVIRONMENT VARIABLES"
echo "======================================================================"

export CUDA_LAUNCH_BLOCKING=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

export HF_HOME="${HF_CACHE_DIR}"
export TRANSFORMERS_CACHE="${HF_CACHE_DIR}"

export TMPDIR="${TMP_DIR}"

# Hugging Face token:
# Set HF_TOKEN before submitting the job, or export it in your environment,
# or store it once in ~/.hf_token (chmod 600) - read below as a fallback.
# Do not hard-code your token into this script.
if [[ -z "${HF_TOKEN:-}" && -f "${HOME}/.hf_token" ]]; then
    export HF_TOKEN="$(cat "${HOME}/.hf_token")"
    echo "HF_TOKEN : loaded from ${HOME}/.hf_token"
fi
export HF_TOKEN="${HF_TOKEN:-}"


echo "HF_HOME  : ${HF_HOME}"
echo "TMPDIR   : ${TMPDIR}"

if [[ -n "${HF_TOKEN}" ]]; then
    echo "HF_TOKEN : configured"
else
    echo "HF_TOKEN : not configured"
fi


# =============================================================================
# Validate input
# =============================================================================

echo
echo "======================================================================"
echo "INPUT VALIDATION"
echo "======================================================================"

if [[ ! -f "${INPUT_FILE}" ]]; then
    echo "ERROR: Input file does not exist:"
    echo "  ${INPUT_FILE}"
    exit 1
fi

echo "Input file found:"
ls -lh "${INPUT_FILE}"


# =============================================================================
# Repository validation
# =============================================================================

echo
echo "======================================================================"
echo "PROJECT VALIDATION"
echo "======================================================================"

if [[ ! -f "src/run_pipeline.py" ]]; then
    echo "ERROR: src/run_pipeline.py not found."
    echo "Current directory:"
    pwd
    echo "Contents:"
    ls -la
    exit 1
fi

echo "Pipeline entry point found:"
echo "  src/run_pipeline.py"


# =============================================================================
# PRE-FLIGHT ¿ ENVIRONMENT CHECK
# =============================================================================

echo
echo "======================================================================"
echo "PRE-FLIGHT 1/3 - ENVIRONMENT CHECK"
echo "======================================================================"

if [[ -f "scripts/env_check.py" ]]; then
    srun python scripts/env_check.py
else
    echo "scripts/env_check.py not found - skipping."
fi


# =============================================================================
# PRE-FLIGHT ¿ SMOKE TEST
# =============================================================================

echo
echo "======================================================================"
echo "PRE-FLIGHT 2/3 - SMOKE TEST"
echo "======================================================================"

if [[ -f "scripts/smoke_test.py" ]]; then
    srun python scripts/smoke_test.py
else
    echo "scripts/smoke_test.py not found - skipping."
fi


# =============================================================================
# PRE-FLIGHT ¿ EXTENDED TEST
# =============================================================================

echo
echo "======================================================================"
echo "PRE-FLIGHT 3/3 - EXTENDED TEST"
echo "======================================================================"

if [[ -f "scripts/extended_test.py" ]]; then
    srun python scripts/extended_test.py
else
    echo "scripts/extended_test.py not found - skipping."
fi


# =============================================================================
# TRAIN ALL MODELS
# =============================================================================

echo
echo "======================================================================"
echo "TRAINING - ALL MODELS"
echo "======================================================================"

# Fail-fast GPU gate: every model family must build, have >0 trainable
# parameters, and complete one forward+backward through the trainer's exact
# input path. Job 29859476 marked all 18 runs failed within 3 minutes; this
# gate stops such a job before the training loop with one clear message.
# Cache is warm on scratch, so this costs a few minutes; safe on requeue.
echo "----------------------------------------------------------------------"
echo "MODEL PROBE GATE (all 6 families, GPU forward+backward)"
echo "----------------------------------------------------------------------"
if ! timeout 45m srun python scripts/probe_models.py; then
    echo "FATAL: model probe failed - see the [FAIL] lines above."
    echo "No training was started. Fix the failing family and resubmit."
    exit 1
fi

TRAIN_START=$(date +%s)

# Wall budget for the deadline manager (requeue-safe: remaining runs continue)
export RUN_WALL_START=$(date +%s)
export RUN_WALL_HOURS=96
# HF_TOKEN stays in the environment — never on a command line (S1)
srun python src/run_experiments.py --config config/experiments.yaml

TRAIN_END=$(date +%s)
TRAIN_DURATION=$((TRAIN_END - TRAIN_START))

echo
echo "Training completed."
echo "Training duration: ${TRAIN_DURATION} seconds"


# =============================================================================
# POST-TRAINING SUMMARY
# =============================================================================

echo
echo "======================================================================"
echo "POST-TRAINING SUMMARY"
echo "======================================================================"

if [[ -f "scripts/verify_matrix.py" ]]; then
    srun python scripts/verify_matrix.py --summary "${OUTPUT_DIR}/runs" || true
fi

if [[ -f "${OUTPUT_DIR}/runs/all_runs_summary.csv" ]]; then
    echo "---- all_runs_summary.csv ----"
    column -s, -t < "${OUTPUT_DIR}/runs/all_runs_summary.csv" || true
fi


# =============================================================================
# Output summary
# =============================================================================

echo
echo "======================================================================"
echo "OUTPUT SUMMARY"
echo "======================================================================"

echo
echo "Output directory:"
echo "  ${OUTPUT_DIR}"

if [[ -d "${OUTPUT_DIR}" ]]; then
    find "${OUTPUT_DIR}" -maxdepth 2 -type f -printf '%p\t%k KB\n' | sort || true
fi

echo
echo "Checkpoint directory:"
echo "  ${CHECKPOINT_DIR}"

if [[ -d "${CHECKPOINT_DIR}" ]]; then
    find "${CHECKPOINT_DIR}" -maxdepth 2 -type f -printf '%p\t%k KB\n' | sort || true
fi


# =============================================================================
# Final status
# =============================================================================

echo
echo "======================================================================"
echo "PIPELINE COMPLETE"
echo "======================================================================"
echo "Job ID        : ${SLURM_JOB_ID:-N/A}"
echo "Node          : ${SLURMD_NODENAME:-N/A}"
echo "Account       : a_jcu_hpc"
echo "Partition     : gpu_cuda"
echo "QoS           : gpu"
echo "GPU           : ${SLURM_JOB_GRES:-N/A}"
echo "CPU           : 16"
echo "Memory        : 100G"
echo "Time limit    : 4 days"
echo "End time      : $(date)"
echo "======================================================================"