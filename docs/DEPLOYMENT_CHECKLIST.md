# Deployment Checklist — IMOS Wave Forecasting on Bunya HPC

> **The FINAL job (`scripts/run_job.slurm`) is self-contained:** it builds the
> conda environment if missing, installs the reporting extras, runs the full
> pre-flight ladder (env_check → smoke_test → extended_test), trains on the
> WHOLE dataset with ALL models (`--model all --epochs 80`), runs GBR predict
> mode, and generates the complete research report on the cluster.
> For the full operator guide (variables, monitoring, export, troubleshooting)
> see [docs/AI_AGENT_HPC_RUNBOOK.md](../docs/AI_AGENT_HPC_RUNBOOK.md).

## Step 1: Get Your Account String
```bash
ssh USERNAME@bunya.rcc.uq.edu.au
groups | tr ' ' '\n' | grep '^a_'
```
Note the result (e.g., `a_uqjdoe1`). You will need this for `--account`.

## Step 2: Set Up SSH Key (Windows PowerShell)
```powershell
cd HpcProject/
powershell -ExecutionPolicy Bypass -File scripts/setup_ssh.ps1
```
Then follow the on-screen instructions to copy your public key to Bunya.

## Step 3: Create Scratch Directory
```bash
ssh bunya "mkdir -p /scratch/user/\$USER/imos_wave/{logs,outputs,checkpoints,src,scripts}"
```

## Step 4: Preprocess & Export Data (local)
```powershell
# 1. Merge/dedup the raw IMOS CSVs + generate the EDA report (preserved pipeline)
python scripts/merge_and_report.py

# 2. Export for the HPC pipeline (validates columns, optional --station filter)
python scripts/export_for_hpc.py --skip-merge
```
This writes `cleaned_data_merged.csv` at the repo root — the file the HPC
toolchain expects (18-column contract: TIME, WHTH, WHTE, WMSH, WWSH, SWSH,
WPPE, WWPP, SWPP, WPTH, WPMH, WPTE, WPDI, WWPD, SWPD, DEPTH, LATITUDE, LONGITUDE).

## Step 5: Upload Data (Windows PowerShell)
```powershell
cd HpcProject/
powershell -ExecutionPolicy Bypass -File scripts/upload_data.ps1 -BunyaUser "your_username"
```
This uploads `cleaned_data_merged.csv`, `src/run_pipeline.py` **and** the job
scripts (`run_job.slurm`, tests, `setup_conda.sh`, `environment.yml`) to
`/scratch/user/$USER/imos_wave/` using `scp` (no rsync on Windows).

## Step 6: Check Storage Quotas
```bash
ssh bunya rquota
```
Ensure you have sufficient space in `/scratch` for the dataset (~65 MB) and model checkpoints (~2-5 GB).

## Step 7: Build Conda Environment (on a compute node)
```bash
ssh bunya
salloc --nodes=1 --ntasks-per-node=1 --cpus-per-task=4 --mem=20G \
       --time=01:00:00 --partition=general --qos=debug \
       --constraint=epyc3 \
       --account=YOUR_ACCOUNT \
       srun --export=PATH,TERM,HOME,LANG --pty /bin/bash -l
# Now on a compute node:
cd /scratch/user/$USER/imos_wave/
bash scripts/setup_conda.sh
exit  # leave compute node
```
**CRITICAL:** Build on `epyc3` for portability across all CPU architectures.
The env is named **`deepseek_env`** and is created from `environment.yml`
when present (fallback: the explicit package list inside `setup_conda.sh`).

## Step 8: Edit the SLURM Script
Open `scripts/run_job.slurm` and replace:
- `CHANGE_ME` with your account string (e.g., `a_uqjdoe1`)
- Uncomment `--mail-type`/`--mail-user` to get failure notifications
- The pipeline is **single-GPU** — the final job requests a whole A100
  (`--gres=gpu:a100:1`) on bun068, currently the only gpu_cuda node NOT under
  a maintenance hold. During maintenance windows Bunya's other GPU nodes show
  `MIXED+PLANNED` and refuse new jobs (`Reason=Priority` even when a slice is
  free) — if the job pends, check `scontrol show node bun068 | grep State`;
  if bun068's A100s are busy, wait or email rcc-support@uq.edu.au for the
  maintenance window.
- For the single-mooring regime, add `--station "-19.3 147.62 28"` to the srun line.
- The job is safe to requeue (`--requeue` is set): checkpoints are atomic and
  training resumes from `fpt_epoch.pt` / `pllama_best.pt`.

## Step 9: Submit the Job
```bash
ssh bunya
cd /scratch/user/$USER/imos_wave/
sbatch scripts/run_job.slurm
```

Predict-only job (after training has produced checkpoints): swap the srun
command in `run_job.slurm` for the commented `--mode predict` variant, e.g.:
```bash
srun python src/run_pipeline.py --mode predict \
    --input /scratch/user/$USER/imos_wave/cleaned_data_merged.csv \
    --output /scratch/user/$USER/imos_wave/outputs \
    --checkpoint_dir /scratch/user/$USER/imos_wave/checkpoints \
    --model gbr
```

## Step 10: Monitor Progress
```bash
squeue --me                          # job status
tail -f logs/slurm-JOBID.out         # live output
tail -f outputs/pipeline.log         # pipeline log
scancel JOBID                        # cancel if needed
```

## Step 11: Retrieve Results
```bash
# On your LOCAL machine:
rsync -avzP -e "ssh -i ~/.ssh/bunya_ed25519" \
    USERNAME@bunya.rcc.uq.edu.au:/scratch/user/USERNAME/imos_wave/outputs/ \
    ./results/
rsync -avzP -e "ssh -i ~/.ssh/bunya_ed25519" \
    USERNAME@bunya.rcc.uq.edu.au:/scratch/user/USERNAME/imos_wave/checkpoints/ \
    ./results/checkpoints/
```
`outputs/` contains: `results.json` (incl. per-station metrics + config),
`predictions.csv` (predict mode), `pipeline.log`.
`checkpoints/` contains: `fpt_best.pt` / `pllama_best.pt` / `gbr_model.pkl`,
`scaler.pkl`, `feature_cols.json`, `feature_importance.csv`.

---

## Quick Reference

| Command | Purpose |
|---------|---------|
| `groups \| grep '^a_'` | Find account string |
| `rquota` | Check storage quotas |
| `squeue --me` | List your jobs |
| `scancel JOBID` | Cancel a job |
| `module load miniforge/26.1.0-0` | Load conda |
| `source $ROOTMINIFORGE/etc/profile.d/conda.sh` | Activate conda shell |
| `conda activate deepseek_env` | Activate the pipeline env |

## GPU Selection Guide

| Budget | GPU | VRAM | Best For |
|--------|-----|------|----------|
| Best (needs approval) | H100 SXM5 ×4 | 320GB total | Llama-3.1-8B full fine-tune |
| Great (any user) | H100 PCIE ×3 | 240GB total | Llama-3.1-8B QLoRA |
| Good (any user) | L40s ×3 | 144GB total | FastPatchTransformer training |
| AMD | MI300x ×4 | 768GB total | Memory-intensive workloads |

## Troubleshooting

| Issue | Solution |
|-------|----------|
| `(base)` in prompt | Run `conda init --reverse` to clean `.bashrc` |
| Job pending forever | Check `--account` with `groups`, try `--qos=debug` |
| CUDA out of memory | Reduce `--llama_batch_size` (default: 4), use L40s instead of H100 |
| "No such file" on compute node | Paths MUST use `/scratch/user/$USER/`, not `/home` |
| DUO MFA fails | Wait 1 hour, then retry with 6-digit passcode |
| Conda env not found | Activate `deepseek_env` after `module load miniforge/26.1.0-0` + `source $ROOTMINIFORGE/etc/profile.d/conda.sh` |

**Support:** rcc-support@uq.edu.au  
**Docs:** https://github.com/UQ-RCC/hpc-docs
