# Patch-Llama — physics-constrained wave-height forecasting

**Patch-Llama** forecasts significant wave height ($H_{1/3}$) from fragmented IMOS buoy
archives by adapting a *frozen, 4-bit quantized* Llama-3.1-8B with a patch embedding and
LoRA, then projecting every forecast onto a physically feasible set (non-negativity,
steepness, depth-breaking, temporal smoothness). It is compared against a persistence
baseline, gradient boosting, a from-scratch patch transformer, and three further
pretrained backbones (Qwen3-8B, Gemma-3-4B, Ministral-3-8B) in frozen and LoRA-adapted
configurations.

> This repository holds the **pipeline and its code**. Datasets, trained weights,
> figures, reports and the manuscript are not stored here.

![End-to-end study pipeline](docs/assets/pipeline.png)

---

## What is in the pipeline

| Stage | What happens | Where |
|---|---|---|
| Archive repair | merge and deduplicate five IMOS NMN exports, drop QARTOD flags `{2,3,4}`, recover mooring identity by complete-linkage clustering of coordinates, fill short interior gaps from each mooring's climatology | [hpc/src/run_pipeline.py](hpc/src/run_pipeline.py) |
| Leak-free representation | causal per-mooring features (incl. the spread ratio $\zeta_t=(H_{e}-H_{s})/H_{s}$), contiguity-aware 48-step windows, chronological 80/10/10 split with a buffer | [hpc/src/run_pipeline.py](hpc/src/run_pipeline.py) |
| Learning | one trainer per family; every run is checkpointed and resumable | [hpc/src/run_experiments.py](hpc/src/run_experiments.py), [hpc/src/models/](hpc/src/models/) |
| Correction and evaluation | vectorised projection onto the feasibility set, then RMSE / $R^2$ / tolerance accuracy | [hpc/src/models/__init__.py](hpc/src/models/__init__.py) |
| Reporting | 100+ figures (PNG + PGF) and LaTeX tables from any run directory | [hpc/reporting/](hpc/reporting/) |

## Repository layout

```
config/                  experiment matrix + reporting configuration
docs/                    guides, design notes, the pipeline figure
  assets/                pipeline.png / pipeline.svg (regenerate with make_pipeline.py)
hpc/
  src/                   the pipeline
    run_pipeline.py        data repair, features, windows, physics layer, persistence
    run_experiments.py     matrix driver: cache the bundle, queue runs, resume, record
    training_logger.py     RunRecorder / TrainSession: atomic checkpoints, epochs.jsonl
    moorings.py            coordinate clustering
    models/                decoder_llm, timesfm_model, chronos_model, moirai_model,
                           patch_regressor + the shared evaluator
  reporting/             figure and table generation, LaTeX emitter
  scripts/               environment, upload, slurm, verification, local-GPU helpers
  environment.yml        conda environment for the cluster
notebooks/               Colab builds of the pipeline (standalone snapshots)
scripts/                 preprocessing toolchain and the HPC adapter
.github/workflows/ci.yml CI: syntax gate + synthetic-data pipeline test
```

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Local pipeline test: synthetic data, CPU only, no model downloads (~1 min)
python hpc/scripts/Pipeline_libraries_test.py
```

### 1. Build the modelling table

Place the raw IMOS exports in `scripts/`, then

```bash
python scripts/merge_and_report.py          # merge + deduplicate + EDA report
python scripts/export_for_hpc.py --skip-merge   # -> cleaned_data_merged.csv (repo root)
```

`export_for_hpc.py` validates the required columns and optionally filters a single
mooring with `--station "LAT LON"`.

### 2. Train the matrix

Edit `input_csv` and `outputs_root` at the top of the config, then

```bash
python hpc/src/run_experiments.py --config config/experiments_local_5090.yaml --dry-run
python hpc/src/run_experiments.py --config config/experiments_local_5090.yaml
```

The driver prepares the data bundle once (`outputs/runs/_shared/`), pre-downloads the
weights, then trains run after run by priority. Every run writes
`outputs/runs/{model}/{hp}/` (`run.json`, `results.json`, `epochs.jsonl`, `best.pt` and per-epoch
checkpoints), so an interrupted run resumes from its last completed epoch. The larger
exploratory sweep (6 families x 3 hyperparameter settings) lives in
`config/experiments.yaml`.

### 3. Generate figures and tables

```bash
python -m hpc.reporting.generate_report --config config/report_config.yaml
```

## Protocols

The paper protocol (batch 4, chronological split) is written out in
`config/experiments_local_5090.yaml`:

| Component | Setting |
|---|---|
| Window | $q=48$ steps (4 days at the 2 h cadence), 35 features |
| Patches | 4 patches x 12 steps, linear projection to $d_{\mathrm{model}}$ + position |
| Backbone | Llama-3.1-8B, 4-bit NF4 with double quantization, bf16 compute, frozen |
| Adapters | LoRA $r=8$, $\alpha=16$, dropout 0.1 on q, k, v, o (0.08 % of weights) |
| Head | mean-pool -> 256 -> 1 |
| Optimiser | AdamW, lr $10^{-4}$, weight decay $10^{-3}$, gradient clip 1.0 |
| Schedule | cosine, 80 epochs max, 10 min, early-stop patience 5 |
| Splits | 80 / 10 / 10 chronological, 48-step buffer, scaler fitted on train only |
| Seed | 42 |
| Physics | $H \geq 0$, $H/L \leq 1/7$, $H/d \leq 0.78$, $|\Delta H| \leq 1.5$ m per 2 h |

## Hardware

Training ran on one NVIDIA H100 PCIe (4g.40gb MIG slice, 42 GB) of the UQ Bunya
cluster for the paper's main models, and on a local server with an NVIDIA RTX 5090
(32 GB) and 64 GB of RAM for the three further backbones. A CPU-only path
(`Pipeline_libraries_test.py`, persistence baseline, reporting) needs no GPU.

## Cluster run

```bash
bash hpc/scripts/upload_data.sh                     # or: pwsh hpc/scripts/upload_data.ps1 -BunyaUser <user>
ssh bunya 'cd /scratch/user/$USER/imos_wave && sbatch scripts/run_job.slurm'
```

The job builds the conda environment, runs the pre-flight ladder
(`env_check` -> `smoke_test` -> `extended_test` -> `probe_models`), trains the matrix,
and verifies the outputs. See [docs/HPC_GUIDE.md](docs/HPC_GUIDE.md) and
[docs/DEPLOYMENT_CHECKLIST.md](docs/DEPLOYMENT_CHECKLIST.md).

A local GPU box follows the same recipe: [hpc/scripts/setup_wsl2.sh](hpc/scripts/setup_wsl2.sh),
then [hpc/scripts/smoke_5090.py](hpc/scripts/smoke_5090.py) as the hardware gate.

## Data

The raw and derived IMOS files are git-ignored and are not redistributed here. They
are available from the corresponding author on reasonable request. The pipeline
expects one CSV with the time column, the wave variables, `DEPTH`, `LATITUDE`,
`LONGITUDE` and the `*_quality_control` flags; `scripts/export_for_hpc.py` checks the
contract before anything is trained.

## Documentation

| Document | Contents |
|---|---|
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | how the stages connect, module by module |
| [docs/PIPELINE_STEPS.md](docs/PIPELINE_STEPS.md) | step-by-step reference for the runner |
| [docs/HPC_GUIDE.md](docs/HPC_GUIDE.md) | verified Bunya facts: storage, SLURM, conda |
| [docs/DEPLOYMENT_CHECKLIST.md](docs/DEPLOYMENT_CHECKLIST.md) | submission checklist |
| [docs/AI_AGENT_HPC_RUNBOOK.md](docs/AI_AGENT_HPC_RUNBOOK.md) | end-to-end operator runbook |

## Status

Research code, actively evolving. The CI gate compiles every module and runs the full
pipeline on synthetic data; it does not download model weights.

The classical baselines (gradient boosting and the from-scratch patch transformer, FPT)
were run in an earlier phase of the study and are reported in the manuscript; this tree
ships the foundation-model trainers, the persistence baseline and the physics layer.

## Contact

Corresponding author — see the manuscript. Please open an issue before reusing the
code outside this study.
