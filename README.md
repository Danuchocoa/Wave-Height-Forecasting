# Physics-Informed Patch-Llama for Ocean Wave Forecasting

Significant wave height (WHTH) forecasting for the IMOS National Mooring Network using
patch-based adaptation of Llama-3.1-8B (QLoRA), climatology-driven data recovery, and a
hard physics-violation correction layer. All model training and prediction runs through
a single HPC pipeline (`hpc/`), fed by the preprocessing toolchain in `scripts/`.

## Core Contributions

1. **Climatology-Based Data Imputation Engine** — reconstructs missing WHTH records
   using monthly baseline statistics from reference years (2011-2014) combined with
   stochastic variance sampling: `mu_monthly + sigma * N(0,1)`. Imputation is now
   **per-station, per-year**: each station is reconstructed from its own reference
   statistics (global fallback), with its real coordinates/depth.
2. **Patch-Based Adaptation of Foundation LLMs** — maps continuous 48-step sequences
   into 4 patches x 4096-d embeddings, eliminating numeric tokenization failure and
   context-window explosion. Llama-3.1-8B loaded in 4-bit NF4 (bfloat16, double-quant),
   LoRA (r=8, alpha=16) on q/k/v/o projections (~0.5% trainable weights).
3. **Hard Physics Violation Correction Layer** — post-processes predictions to obey
   fluid-dynamic laws: non-negativity, Stokes steepness (H/L <= 1/7), McCowan depth
   breaking (H/d <= 0.78), and temporal smoothness (|dWHTH| <= 1.5 m / 2 h). Stokes and
   McCowan now use real per-sample peak period (WPPE) and depth.
4. **DataGuard Feature Engineering & Leakage Isolation** — wave-spread differential
   coefficient `dH_t = (WHTE - WHTH) / WMSH`; causal shift-before-rolling statistics;
   chronological 80/10/10 split with a 4-day buffer gap to eliminate temporal leakage.
   All lags/rolling stats are computed **per station** so windows never cross station
   boundaries; the feature matrix includes station coordinates.

## Architecture

```
┌─────────────────────────── PRESERVED PREPROCESSING (local, CPU) ───────────────────────────┐
│  scripts/merge_and_report.py      raw IMOS CSVs -> merged_wave_data.csv + merge summary   │
│        └─ scripts/generate_merged_eda.py   -> IMOS_Wave_EDA_Report_Merged.pdf + figures   │
│  scripts/eda_report.py, generate_report.py    single-file EDA reports                      │
│  scripts/step1_llm_cleaning.py    LSTM anomaly cleaning -> cleaned_data.csv                │
└────────────────────────────────────────────────────────────────────────────────────────────┘
                                         │
                          scripts/export_for_hpc.py   (adapter: validates 18 columns,
                                         │            optional --station filter)
                                         ▼
                          cleaned_data_merged.csv  (repo root)
                                         │
┌──────────────────────────── HPC PIPELINE (single source of truth) ────────────────────────┐
│  hpc/scripts/upload_data.*      -> /scratch/user/$USER/imos_wave/{src,scripts,data}       │
│  hpc/scripts/run_job.slurm      -> sbatch -> hpc/src/run_pipeline.py                      │
│       run_pipeline.py --mode train    per-station impute -> per-station features ->       │
│                                        station-aware windows -> 80/10/10 split ->         │
│                                        FPT / GBR / Llama-QLoRA -> physics_correct ->      │
│                                        results.json + checkpoints/                        │
│       run_pipeline.py --mode predict   load scaler+checkpoint -> predictions.csv          │
│  Outputs:  /scratch/user/$USER/imos_wave/outputs/     (results.json, predictions.csv,     │
│            /scratch/user/$USER/imos_wave/checkpoints/  pipeline.log, feature_importance)  │
└────────────────────────────────────────────────────────────────────────────────────────────┘
                                         │
                                 rsync -> ./results/  (local)
```

## Repository Structure

```
├── scripts/                 # Preprocessing toolchain (PRESERVED) + adapter
│   ├── merge_and_report.py  #   merge/dedup entry point -> merged_wave_data.csv
│   ├── generate_merged_eda.py  # merged-dataset EDA PDF
│   ├── eda_report.py        #   raw single-CSV EDA
│   ├── generate_report.py   #   publication-grade EDA PDF
│   ├── step1_llm_cleaning.py   # LSTM anomaly cleaning -> cleaned_data.csv
│   └── export_for_hpc.py    #   adapter -> cleaned_data_merged.csv (HPC input)
├── hpc/                     # HPC pipeline (single source of truth for models)
│   ├── HPC_GUIDE.md         #   verified Bunya cluster facts (storage, SLURM, conda)
│   ├── DEPLOYMENT_CHECKLIST.md
│   ├── PIPELINE_STEPS.md    #   step-by-step reference for run_pipeline.py
│   ├── environment.yml      #   conda env deepseek_env (PyTorch CUDA 12.4 + HF stack)
│   ├── scripts/             #   slurm, setup, upload, env-check, smoke tests
│   └── src/run_pipeline.py  #   production pipeline runner (train + predict modes)
├── docs/                    # merge statistics, pipeline diagram
├── requirements.txt         # local preprocessing/EDA deps (HPC env lives in hpc/)
└── README.md
```

## Quickstart (Local)

```bash
pip install -r requirements.txt

# Verify the HPC pipeline runs locally (synthetic data, no GPU, ~2 min)
python hpc/scripts/Pipeline_libraries_test.py
```

Local dry-run of the pipeline itself (GBR only — no HF/GPU needed):

```bash
python hpc/src/run_pipeline.py --input your_data.csv --output outputs --model gbr --epochs 3
python hpc/src/run_pipeline.py --mode predict --input your_data.csv \
    --output outputs --checkpoint_dir outputs/checkpoints --model gbr
```

Handy extras (all documented in `hpc/PIPELINE_STEPS.md`): `--config file.json`
(hyperparameter overlay, e.g. `{"epochs": 20, "split": [0.7, 0.15, 0.15]}`),
`--predict-from "2025-06-01"` (rolling forecasts), `--no-impute`,
`--no-qc-filter`, `--seed N`. CI runs the local pipeline test on every
push/PR (`.github/workflows/ci.yml`).

## Data Flow (End to End)

```bash
# 1. Preprocess (raw IMOS CSVs placed in scripts/)
python scripts/merge_and_report.py

# 2. Export for HPC (writes cleaned_data_merged.csv to the repo root)
python scripts/export_for_hpc.py --skip-merge

# 3. Upload + submit (see hpc/DEPLOYMENT_CHECKLIST.md)
powershell -File hpc/scripts/upload_data.ps1 -BunyaUser <user>
ssh bunya 'cd /scratch/user/$USER/imos_wave && sbatch scripts/run_job.slurm'

# 4. Predict with a trained model (HPC or locally)
python hpc/src/run_pipeline.py --mode predict --input cleaned_data_merged.csv \
    --output outputs --checkpoint_dir checkpoints --model gbr

# 5. Retrieve results
rsync -avzP USERNAME@bunya:/scratch/user/USERNAME/imos_wave/outputs/ ./results/
```

## Multi-Station Support

The pipeline trains on **all moorings** by default. Station identity is
coordinate-based clustering (complete linkage at 0.01° ≈ 1 km) that merges GPS
micro-variants between deployments into physical moorings — the merged dataset
clusters into **7 moorings** (4 with WHTH data; 3 southern QLD moorings have
zero WHTH records and contribute nothing). DEPTH is a feature, not identity.

- Feature engineering (lags, rolling stats, target) is computed per mooring
  block, and sequence windows are **time-contiguous**: every step inside a
  48-step window must be ≤ 3 h apart, so a window is genuinely a 4-day span.
- Short data gaps (≤ `--impute-max-gap` bins, default 12 = 24 h) are filled by
  gap-aware climatology imputation; long deployment gaps are left alone.
  Disable with `--no-impute`.
- Rows with `WHTH_quality_control` ∈ {2,3,4} (bad/probably-bad/raw) are
  dropped on load; keep them with `--no-qc-filter`.
- Per-mooring metrics are reported in `results.json` under `per_station`.
- The original single-station regime is reproducible with:
  `--station "-19.3 147.62 28"` (the point is mapped to its mooring cluster).

> **Benchmark comparability:** the results table below was produced by the
> pre-migration single-station pipeline on a curated continuous series — it is
> not reproducible from the current merged dataset and is kept for reference
> only. The feature matrix includes LATITUDE/LONGITUDE and station semantics
> changed with the mooring clustering (v2.1), so checkpoints trained before
> this migration are incompatible (retrain required).

## HPC Quickstart (Bunya)

> **The final research-paper run happens on Bunya, not locally.** The slurm
> job is self-contained: it builds the environment, runs all pre-flight
> checks, trains on the whole dataset with all models, and generates the full
> report on the cluster. Operators (or an AI agent with HPC access) should
> follow **[docs/AI_AGENT_HPC_RUNBOOK.md](docs/AI_AGENT_HPC_RUNBOOK.md)** —
> it covers variables, deploy, monitoring, and exporting everything for the
> paper.

See [hpc/HPC_GUIDE.md](hpc/HPC_GUIDE.md), [hpc/DEPLOYMENT_CHECKLIST.md](hpc/DEPLOYMENT_CHECKLIST.md),
and [hpc/PIPELINE_STEPS.md](hpc/PIPELINE_STEPS.md) (step-by-step reference:
data loading → feature engineering → physics correction → models → main).
Summary:

```bash
# 1. export data (scripts/export_for_hpc.py) + upload (hpc/scripts/upload_data.ps1 or .sh)
# 2. build conda env 'deepseek_env' on a compute node (hpc/scripts/setup_conda.sh)
# 3. verify: python scripts/env_check.py && python scripts/smoke_test.py
# 4. submit:  sbatch scripts/run_job.slurm
```

Before submitting on the HPC, set your HuggingFace token (never commit it):

```bash
export HF_TOKEN=hf_xxxx
```

## Colab Notebook (full pipeline on Google Colab)

`IMOS_pipeline_colab.ipynb` (repo root) is a self-contained build of the whole
pipeline for Google Colab — the complete `hpc/` system (training, pre-flight
ladder, reporting) embedded verbatim. It reads `MyDrive/cleaned_data_merged.csv`
and writes everything to `MyDrive/IMOS/`.

```bash
# (Re)build the notebook from the repo (single source of truth):
pip install nbformat
python scripts/build_colab_notebook.py                # placeholder-token build (committed)
python scripts/build_colab_notebook.py --personal     # personal build with the real HF token -> dist/
```

Upload the notebook to Colab, select **Runtime → Change runtime type → A100 GPU**
(Pro+), and **Run all**. The cells mirror the slurm job stages: env bootstrap →
pre-flight ladder (env_check / smoke_test / extended_test — Colab-adapted
copies in `scripts/colab/`) → `--model all --epochs 80 --batch_size 128
--llama_batch_size 4` → GBR predict → research report. If a session dies,
re-running resumes from the atomic checkpoints on Drive (FPT epoch-level,
Llama best-level; GBR re-runs its search).

> **Llama training is mandatory.** The committed notebook contains a token
> placeholder and fails fast at the environment cell if it is missing; the
> `--personal` build bakes the real HF token into `dist/` (git-ignored) per
> the owner's instruction that the token lives directly in the code. Do not
> share the personal build.

`IMOS_eval_colab.ipynb` is the evaluation-only companion (built by
`scripts/build_eval_notebook.py`): it reads the Drive artifacts and computes
R² / RMSE / MAE / bias / tolerance-accuracy for every trained model — no
training, CPU-only, and safe to run in a second tab while the main notebook
is still training Llama.

## Data Access

Raw and cleaned IMOS data files (up to 65 MB) are **not** stored in this repository
(git-ignored). They are available on request from the repository owner.

## Results

> **N7 — legacy benchmark (kept for reference only).** The table below was
> produced by the pre-migration single-station pipeline (H100 PCIe MIG
> 4g.40gb, QLoRA) on a curated continuous single-station series. It is NOT
> reproducible from the current merged dataset and predates the mooring
> clustering and time-contiguous windowing (v2.1) — retrain to get
> comparable numbers.

| Model | RMSE (m) | R2 | Regime |
|---|---|---|---|
| Persistence | 0.2413 | 0.2874 | legacy single-station |
| FastPatchTransformer | 0.2055 | 0.4830 | legacy single-station |
| GradientBoosting | 0.1985 | 0.5155 | legacy single-station |
| Patch-Llama-3.1-8B + LoRA | (in training) | — | — |

First v2.1 run (pooled multi-mooring, GBR, CPU dry-run on the merged dataset):
**RMSE 0.2311 m / R2 0.5491** on 10,899 test rows (persistence 0.2951 / 0.2697) —
for reference only; the proper benchmark run belongs on the HPC GPU.

## License

Research code — private repository. Contact the owner before reuse.
