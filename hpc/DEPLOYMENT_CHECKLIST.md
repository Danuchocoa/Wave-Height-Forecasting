# Deployment Checklist — IMOS Wave Forecasting on Bunya HPC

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
ssh bunya "mkdir -p /scratch/user/\$USER/imos_wave/{logs,outputs,checkpoints,src}"
```

## Step 4: Upload Data (Windows PowerShell)
```powershell
cd HpcProject/
powershell -ExecutionPolicy Bypass -File scripts/upload_data.ps1 -BunyaUser "your_username"
```
This uploads `cleaned_data_merged.csv` and `src/run_pipeline.py` to `/scratch/user/$USER/imos_wave/` using `scp` (no rsync on Windows).

## Step 5: Check Storage Quotas
```bash
ssh bunya rquota
```
Ensure you have sufficient space in `/scratch` for the dataset (~65 MB) and model checkpoints (~2-5 GB).

## Step 6: Build Conda Environment (on a compute node)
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

## Step 7: Edit the SLURM Script
Open `scripts/run_job.slurm` and replace:
- `CHANGE_ME` with your account string (e.g., `a_uqjdoe1`)
- Adjust `--gres=gpu:h100:3` if targeting different GPUs:
  - L40s (3×48GB): `--gres=gpu:l40s:3`
  - A100 (3×80GB): `--gres=gpu:a100:3`
  - H100 SXM5 (4×80GB): `--gres=gpu:h100:4` (needs `--partition=gpu_sxm --qos=sxm` — approved users only)

## Step 8: Submit the Job
```bash
ssh bunya
cd /scratch/user/$USER/imos_wave/
sbatch scripts/run_job.slurm
```

## Step 9: Monitor Progress
```bash
squeue --me                          # job status
tail -f logs/slurm-JOBID.out         # live output
tail -f outputs/pipeline.log         # pipeline log
scancel JOBID                        # cancel if needed
```

## Step 10: Retrieve Results
```bash
# On your LOCAL machine:
rsync -avzP -e "ssh -i ~/.ssh/bunya_ed25519" \
    USERNAME@bunya.rcc.uq.edu.au:/scratch/user/USERNAME/imos_wave/outputs/ \
    ./results/
```
Outputs include: `results.json`, `feature_importance.csv`, `pipeline.log`, model checkpoints.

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
| Conda env not found | Ensure `conda config --set envs_dirs` points to `/scratch` |

**Support:** rcc-support@uq.edu.au  
**Docs:** https://github.com/UQ-RCC/hpc-docs
