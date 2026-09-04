#!/bin/bash --login
# =============================================================================
# run_job.slurm ¿ FINAL RUN for the research paper on Bunya HPC
# =============================================================================
#
# Complete end-to-end execution:
#   1. Environment bootstrap / validation
#   2. Pre-flight environment check
#   3. Smoke test
#   4. Extended test
#   5. Train all models
#   6. Profile trained models
#   7. GBR prediction
#   8. Generate research report
#   9. Generate final report
#
# Bunya HPC resources:
#   GPU: 1x NVIDIA A100 (80 GB) on bun068 — the only gpu_cuda node not under a
#        maintenance hold (all H100 / MIG / L40s nodes are MIXED+PLANNED and
#        refuse new jobs during maintenance windows)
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
#SBATCH --gres=gpu:a100:1

#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=4-00:00:00

#SBATCH --account=a_jcu_hpc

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
echo "WHTH PREDICTION PIPELINE ¿ BUNYA HPC"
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
echo "GPU           : NVIDIA A100 80GB x1"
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
# Python dependencies
# =============================================================================

echo
echo "======================================================================"
echo "INSTALL / UPDATE PYTHON DEPENDENCIES"
echo "======================================================================"

python -m pip install --quiet --upgrade pip

python -m pip install --quiet \
    numpy \
    pandas \
    scipy \
    matplotlib \
    seaborn \
    scikit-learn \
    statsmodels \
    transformers \
    accelerate \
    peft \
    bitsandbytes \
    tokenizers \
    safetensors \
    pyyaml \
    psutil \
    networkx \
    Pillow

echo "Python dependencies installed."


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
# Set HF_TOKEN before submitting the job, or export it in your environment.
# Do not hard-code your token into this script.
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
echo "PRE-FLIGHT 1/3 ¿ ENVIRONMENT CHECK"
echo "======================================================================"

if [[ -f "env_check.py" ]]; then
    srun python env_check.py
else
    echo "env_check.py not found ¿ skipping."
fi


# =============================================================================
# PRE-FLIGHT ¿ SMOKE TEST
# =============================================================================

echo
echo "======================================================================"
echo "PRE-FLIGHT 2/3 ¿ SMOKE TEST"
echo "======================================================================"

if [[ -f "smoke_test.py" ]]; then
    srun python smoke_test.py
else
    echo "smoke_test.py not found ¿ skipping."
fi


# =============================================================================
# PRE-FLIGHT ¿ EXTENDED TEST
# =============================================================================

echo
echo "======================================================================"
echo "PRE-FLIGHT 3/3 ¿ EXTENDED TEST"
echo "======================================================================"

if [[ -f "extended_test.py" ]]; then
    srun python extended_test.py
else
    echo "extended_test.py not found ¿ skipping."
fi


# =============================================================================
# TRAIN ALL MODELS
# =============================================================================

echo
echo "======================================================================"
echo "TRAINING ¿ ALL MODELS"
echo "======================================================================"

TRAIN_START=$(date +%s)

srun python src/run_pipeline.py \
    --input "${INPUT_FILE}" \
    --output "${OUTPUT_DIR}" \
    --checkpoint_dir "${CHECKPOINT_DIR}" \
    --model all \
    --epochs 80 \
    --batch_size 128 \
    --llama_batch_size 4 \
    --hf_token "${HF_TOKEN}"

TRAIN_END=$(date +%s)
TRAIN_DURATION=$((TRAIN_END - TRAIN_START))

echo
echo "Training completed."
echo "Training duration: ${TRAIN_DURATION} seconds"


# =============================================================================
# MODEL PROFILING
# =============================================================================

echo
echo "======================================================================"
echo "MODEL PROFILING"
echo "======================================================================"

if [[ -f "src/profile_models.py" ]]; then
    srun python src/profile_models.py \
        --input "${INPUT_FILE}" \
        --output "${OUTPUT_DIR}" \
        --checkpoint_dir "${CHECKPOINT_DIR}"
else
    echo "src/profile_models.py not found ¿ skipping profiler."
fi


# =============================================================================
# GBR PREDICTION
# =============================================================================

echo
echo "======================================================================"
echo "GBR PREDICTION"
echo "======================================================================"

if [[ -f "src/run_pipeline.py" ]]; then
    srun python src/run_pipeline.py \
        --input "${INPUT_FILE}" \
        --output "${OUTPUT_DIR}" \
        --checkpoint_dir "${CHECKPOINT_DIR}" \
        --model gbr \
        --predict
else
    echo "Pipeline script not found ¿ skipping GBR prediction."
fi


# =============================================================================
# REPORT GENERATION
# =============================================================================

echo
echo "======================================================================"
echo "REPORT GENERATION"
echo "======================================================================"

if [[ -f "src/generate_report.py" ]]; then
    srun python src/generate_report.py \
        --input "${INPUT_FILE}" \
        --output "${OUTPUT_DIR}" \
        --checkpoint_dir "${CHECKPOINT_DIR}"
else
    echo "src/generate_report.py not found ¿ skipping report generation."
fi


# =============================================================================
# FINAL REPORT
# =============================================================================

echo
echo "======================================================================"
echo "FINAL REPORT"
echo "======================================================================"

if [[ -f "src/final_report.py" ]]; then
    srun python src/final_report.py \
        --input "${INPUT_FILE}" \
        --output "${OUTPUT_DIR}" \
        --checkpoint_dir "${CHECKPOINT_DIR}"
else
    echo "src/final_report.py not found ¿ skipping final report."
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
echo "GPU           : A100 80GB x1"
echo "CPU           : 16"
echo "Memory        : 100G"
echo "Time limit    : 4 days"
echo "End time      : $(date)"
echo "======================================================================"