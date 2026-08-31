# Physics-Informed Patch-Llama for Ocean Wave Forecasting

Significant wave height (WHTH) forecasting for the IMOS National Mooring Network using
patch-based adaptation of Llama-3.1-8B (QLoRA), climatology-driven data recovery, and a
hard physics-violation correction layer.

## Core Contributions

1. **Climatology-Based Data Imputation Engine** — reconstructs missing WHTH records
   (2007-2010 gap; 156,679 records, 67 stations) using monthly baseline statistics from
   reference years (2011-2014) combined with stochastic variance sampling:
   `mu_monthly + sigma * N(0,1)`.
2. **Patch-Based Adaptation of Foundation LLMs** — maps continuous 48-step sequences
   into 4 patches x 4096-d embeddings, eliminating numeric tokenization failure and
   context-window explosion. Llama-3.1-8B loaded in 4-bit NF4 (bfloat16, double-quant),
   LoRA (r=8, alpha=16) on q/k/v/o projections (~0.5% trainable weights).
3. **Hard Physics Violation Correction Layer** — post-processes predictions to obey
   fluid-dynamic laws: non-negativity, Stokes steepness (H/L <= 1/7), McCowan depth
   breaking (H/d <= 0.78), and temporal smoothness (|dWHTH| <= 1.5 m / 2 h).
4. **DataGuard Feature Engineering & Leakage Isolation** — replaces collinear
   WHTE/WMSH predictors (r > 0.98) with the wave-spread differential coefficient
   `dH_t = (WHTE - WHTH) / WMSH`; causal shift-before-rolling statistics; 80/10/10
   chronological split with a 4-day buffer gap to eliminate temporal leakage.

## Repository Structure

```
├── src/                     # Core package
│   ├── agent/               #   single-agent forecast runner
│   ├── benchmark/           #   dual-tier benchmark logic
│   ├── data/                #   DataGuard preprocessing (dH_t, causal features)
│   ├── models/              #   FastPatchTransformer, PatchLLM (QLoRA)
│   └── tools/               #   hydrodynamic physics validator
├── notebooks/               # End-to-end pipelines
│   ├── WHTH_Prediction_Pipeline.ipynb
│   ├── WHTH_Prediction_Pipeline_Kaggle.ipynb
│   └── Pipeline_libraries_test.ipynb      # Colab smoke-test (synthetic data)
├── scripts/                 # Standalone pipeline scripts (EDA, cleaning, merge, training)
├── hpc/                     # UQ RCC Bunya cluster deployment
│   ├── HPC_GUIDE.md         #   verified cluster facts (storage, SLURM, conda)
│   ├── DEPLOYMENT_CHECKLIST.md
│   ├── scripts/             #   slurm, setup, upload, env-check, smoke tests
│   └── src/run_pipeline.py  #   production pipeline runner
└── docs/                    # merge statistics, pipeline diagram
```

## Quickstart (Local)

```bash
pip install numpy pandas scipy matplotlib seaborn scikit-learn statsmodels \
            torch transformers accelerate peft bitsandbytes tokenizers safetensors

# Verify everything works (synthetic data, no GPU, ~2 min)
python hpc/scripts/Pipeline_libraries_test.py
```

## Quickstart (Bunya HPC)

See [hpc/HPC_GUIDE.md](hpc/HPC_GUIDE.md) and [hpc/DEPLOYMENT_CHECKLIST.md](hpc/DEPLOYMENT_CHECKLIST.md).
Summary:

```bash
# 1. upload data + scripts (see hpc/scripts/upload_data.ps1 or .sh)
# 2. build conda env on a compute node (hpc/scripts/setup_conda.sh)
# 3. verify: python scripts/env_check.py && python scripts/smoke_test.py
# 4. submit:  sbatch scripts/run_job.slurm
```

Before submitting on the HPC, set your HuggingFace token (never commit it):

```bash
export HF_TOKEN=hf_xxxx
```

## Data Access

Raw and cleaned IMOS data files (up to 65 MB) are **not** stored in this repository
(git-ignored). They are available on request from the repository owner.

## Results (H100 PCIe MIG 4g.40gb, QLoRA)

| Model | RMSE (m) | R2 |
|---|---|---|
| Persistence | 0.2413 | 0.2874 |
| FastPatchTransformer | 0.2055 | 0.4830 |
| GradientBoosting | 0.1985 | 0.5155 |
| Patch-Llama-3.1-8B + LoRA | (in training) | — |

## License

Research code — private repository. Contact the owner before reuse.
