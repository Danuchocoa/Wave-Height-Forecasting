# AI Agent Runbook — Final HPC Run for the IMOS Wave-Forecasting Paper

> **Audience:** an AI agent (or careful human) on a PC with SSH access to the
> Bunya HPC. Your job: check the variables, deploy, run the pre-flight ladder,
> submit the FINAL job, monitor it, and export everything for the paper.
> The slurm job is self-contained — it builds its own environment, runs its own
> checks, trains on the WHOLE dataset with ALL models, and generates the full
> research report on the cluster.

## 0. What this system is (30 seconds)

1. `hpc/src/run_pipeline.py` — the training/prediction pipeline: per-mooring
   feature engineering (35 features), time-contiguous 4-day windows,
   gap-aware imputation, QC filtering, physics correction, and three models
   (Persistence / FastPatchTransformer / GradientBoosting / Llama-3.1-8B QLoRA).
2. `hpc/reporting/` — the reporting system: generates 100+ figures (PNG 300 DPI +
   LaTeX PGFPlots sources), tables, `main.tex`, and a catalog, all on the HPC.
3. `hpc/scripts/run_job.slurm` — the FINAL job that chains: environment bootstrap
   → pre-flight checks → full training → GBR predict → report generation.

> ⚠️ **Security note (read once):** `run_job.slurm` contains a hardcoded
> HuggingFace token (owner's explicit instruction). If this repository is ever
> shared outside the team, rotate that token at huggingface.co/settings/tokens
> and re-set it. Do not remove it from the file — the owner wants it there.

## 1. Access

```bash
ssh USERNAME@bunya.rcc.uq.edu.au     # UQ creds + DUO MFA (6-digit, no spaces)
```
Recommended `~/.ssh/config` (already created by `hpc/scripts/setup_ssh.ps1`):
```
Host bunya
    HostName bunya.rcc.uq.edu.au
    User YOUR_USERNAME
    IdentityFile ~/.ssh/bunya_ed25519
    Port 22
    ServerAliveInterval 60
```
Jobs MUST run from `/scratch/user/$USER/imos_wave` (never `/home`).
`/scratch` purges after 90 days — export results promptly (see §7).

## 2. Variables to check BEFORE first deploy

Open `hpc/scripts/run_job.slurm` and verify (all are intentionally hardcoded):

| Line | Variable | How to verify |
|---|---|---|
| `#SBATCH --account=...` | SLURM account | On Bunya: `groups | tr ' ' '\n' | grep '^a_'` — must start with `a_`. If the hardcoded value does NOT start with `a_` or is wrong, replace it with your `a_...` string. |
| `#SBATCH --mail-user=...` | notification email | Replace with the paper owner's email if different. |
| `export HF_TOKEN="hf_..."` | HF token | Keep as-is (owner instruction). If invalid, Llama is skipped (job continues). |

Also check the upload script variable:
- `upload_data.ps1 -BunyaUser <YOUR_UQ_USERNAME>` (Windows) or
  `export BUNYA_USER=<YOUR_UQ_USERNAME>` before `bash hpc/scripts/upload_data.sh`.

## 3. First-time deploy (one time, then re-run whenever code changes)

```powershell
cd <repo root>
powershell -ExecutionPolicy Bypass -File hpc/scripts/upload_data.ps1 -BunyaUser <username>
```
This uploads: the dataset (`cleaned_data_merged.csv` from repo root — produce it
first with `python scripts/export_for_hpc.py --skip-merge` if missing),
`hpc/src/`, the job scripts (slurm + tests + setup + profiler), **the reporting
system** (`hpc/reporting/`), `config/*.yaml`, and `requirements-report.txt`.

Verify the remote tree:
```bash
ssh bunya 'ls /scratch/user/$USER/imos_wave/'
# expect: cleaned_data_merged.csv  checkpoints/  config/  hpc/  logs/
#         outputs/  reports/  scripts/  src/
ssh bunya 'ls /scratch/user/$USER/imos_wave/hpc/reporting/'
# expect: generate_report.py  report_core.py  data_access.py  profiler.py
#         pgf_writer.py  latex_gen.py  diagrams.py  __init__.py  plots/
```

## 4. Pre-flight ladder (run once after every re-upload, before the big job)

These are quick checks the big job also runs itself; run them manually first to
catch problems cheaply. They can run on the login node (env_check) or under a
debug salloc (smoke/extended):

```bash
ssh bunya
module load miniforge/26.1.0-0
source $ROOTMINIFORGE/etc/profile.d/conda.sh
conda activate deepseek_env        # if missing: see §8 row "conda env missing"
cd /scratch/user/$USER/imos_wave
python scripts/env_check.py        # expect: "ALL CRITICAL CHECKS PASSED — ready to sbatch"
salloc --nodes=1 --ntasks-per-node=1 --cpus-per-task=4 --mem=20G \
       --time=01:00:00 --partition=general --qos=debug \
       --constraint=epyc3 --account=a_YOURACCOUNT \
       srun --export=PATH,TERM,HOME,LANG --pty /bin/bash -l
python scripts/smoke_test.py       # expect: "SMOKE TEST PASSED — all 7 stages verified"
python scripts/extended_test.py    # expect: "EXTENDED VERIFICATION COMPLETE"
exit
```

## 5. Submit the FINAL job

```bash
ssh bunya 'cd /scratch/user/$USER/imos_wave && sbatch scripts/run_job.slurm'
```
What the job does, in order (it stops on ANY failure — `set -euo pipefail`):
1. builds `deepseek_env` from `environment.yml` if it does not exist
   (PyTorch CUDA 12.4 + full HF stack),
2. pip-installs the 4 small reporting extras (pinned ranges; never touches the
   scientific stack),
3. runs env_check → smoke_test → extended_test,
4. **FINAL TRAINING**: whole `cleaned_data_merged.csv`, all 7 moorings,
   `--model all --epochs 80` (FPT + GBR + Llama-3.1-8B QLoRA) with a background
   GPU/CPU resource sampler,
5. predict mode (GBR) → `outputs/predictions.csv`,
6. report generation → `reports/` (figures, LaTeX, catalog).

Walltime is 4 days (the gpu QoS allows up to 7); the job requeues on preemption
and training resumes from atomic checkpoints.

## 6. Monitor

```bash
ssh bunya 'squeue --me'
ssh bunya 'tail -f /scratch/user/$USER/imos_wave/logs/slurm-JOBID.out'
ssh bunya 'tail -f /scratch/user/$USER/imos_wave/outputs/pipeline.log'
```
Expected markers in `outputs/pipeline.log`:
- `Moorings clustered at 0.01 deg: 7` (4 with WHTH)
- `Window contiguity check: ... — OK`
- `Persistence/FPT/GBR/LLAMA: RMSE=... R2=...` lines
- `Results saved: .../results.json` then `PIPELINE COMPLETE`
Then in `logs/slurm-JOBID.out`:
- `[3/6] Pre-flight checks ... PASSED`
- `[6/6] Generating the research report ...` → `REPORT COMPLETE in X min: N figures, 0 failed, 9 sections`

## 7. Export everything for the paper

```bash
# on the LOCAL machine:
mkdir -p results reports_export
rsync -avzP -e "ssh -i ~/.ssh/bunya_ed25519" \
    USERNAME@bunya.rcc.uq.edu.au:/scratch/user/USERNAME/imos_wave/outputs/ \
    ./results/
rsync -avzP -e "ssh -i ~/.ssh/bunya_ed25519" \
    USERNAME@bunya.rcc.uq.edu.au:/scratch/user/USERNAME/imos_wave/checkpoints/ \
    ./results/checkpoints/
rsync -avzP -e "ssh -i ~/.ssh/bunya_ed25519" \
    USERNAME@bunya.rcc.uq.edu.au:/scratch/user/USERNAME/imos_wave/reports/ \
    ./reports_export/
```
`results/` contains: `results.json` (all models + per-mooring metrics + full
config), `predictions_*.csv`, `predictions.csv`, `pipeline.log`,
`profiler.jsonl`. `reports_export/` contains the paper figures + `main.tex` —
compile locally per `reports_export/COMPILE_LOCALLY.md` (pdflatex twice).

## 8. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| Job pending forever (`PD`) | Wrong `--account` (must start `a_` — `groups | grep '^a_'`), QoS limit, or a **maintenance hold**: if GPU nodes show `MIXED+PLANNED` (`scontrol show node bun068 | grep State`), new jobs are refused until the window closes — wait, or email rcc-support@uq.edu.au for the end time. Try `--qos=debug` for a 1h test job. |
| `conda: command not found` in a manual shell | `module load miniforge/26.1.0-0 && source $ROOTMINIFORGE/etc/profile.d/conda.sh` first. The slurm job does this itself. |
| `deepseek_env` missing in manual checks | Run `bash scripts/setup_conda.sh` inside a salloc (or just submit the final job — it builds the env automatically). |
| HF token `[FAIL]` | Llama is skipped by the pipeline; FPT/GBR still train. Rotate the token at huggingface.co and update the slurm file. |
| CUDA out of memory | Reduce `--llama_batch_size 4` → `2`. (Single-GPU by design.) |
| `No such file: .../cleaned_data_merged.csv` | Re-run the upload step; produce the CSV locally first with `python scripts/export_for_hpc.py --skip-merge`. |
| Report figures failed | Read `reports/failed_plots.log`; most failures are missing artifacts (e.g. no `fpt_history` if FPT was skipped) and are safe to note in the paper. |
| Slurm output shows "Pre-flight ... FAILED" | Read the failing stage's output above the marker; fix, re-upload, re-run the ladder manually (§4). |
| Scratch purged (90 days) | Re-run §3 (upload) — the job rebuilds the environment and re-trains from scratch. |

## 9. Success criteria (checklist for the paper)

- [ ] `outputs/results.json` has `Persistence`, `FastPatchTransformer`,
      `GradientBoosting`, `Llama-3.1-8B+LoRA` + `per_station` + `config`
      (n_imputed, n_qc_dropped, split_by_mooring, …)
- [ ] `outputs/predictions_{FPT,GBR,Llama}.csv` + `predictions.csv` exist
- [ ] `outputs/profiler.jsonl` has GPU/CPU rows (HPC section figures)
- [ ] `checkpoints/` has `fpt_best.pt`, `pllama_best.pt`, `gbr_model.pkl`,
      `scaler.pkl`, `feature_cols.json`
- [ ] `reports/` has `main.tex`, `sections/01..09`, `figures/` with 100+
      `.png`+`.tex` pairs, `tables/`, `diagrams/`, `README.md`,
      `COMPILE_LOCALLY.md`, and an empty/missing `failed_plots.log`
- [ ] Local: `pdflatex main.tex` (×2) compiles the full report

## 10. Re-run recipe (e.g. after code changes)

1. Update code locally → `upload_data.*` again (it syncs everything incl.
   `--delete` for stale files).
2. Run the manual ladder (§4) or just submit — the job re-checks everything.
3. `sbatch scripts/run_job.slurm` → monitor (§6) → export (§7).
