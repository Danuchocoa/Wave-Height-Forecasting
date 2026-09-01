# Bunya HPC Guide — IMOS Wave Forecasting

> **Source:** All facts verified against [UQ-RCC/hpc-docs](https://github.com/UQ-RCC/hpc-docs).
> Last updated: 2026-07.

---

## 1. Access & Authentication

**Hostname:** `bunya.rcc.uq.edu.au`, port 22.

**UQ Users:** Use UQ credentials + DUO MFA (6-digit passcode, no spaces).  
*Source: [Bunya-User-Guide.md § Connecting](https://github.com/UQ-RCC/hpc-docs/blob/main/guides/Bunya-User-Guide.md)*

**QCIF (non-UQ) Users:** Use QSAC credentials from `https://services.qriscloud.org.au/credential`.  
*Source: [Bunya-User-Guide.md](https://github.com/UQ-RCC/hpc-docs/blob/main/guides/Bunya-User-Guide.md)*

### SSH Key Setup
```bash
ssh-keygen -t ed25519 -f ~/.ssh/bunya_ed25519 -C "bunya-hpc"
ssh-copy-id -i ~/.ssh/bunya_ed25519.pub USERNAME@bunya.rcc.uq.edu.au
```

Add to `~/.ssh/config`:
```
Host bunya
    HostName bunya.rcc.uq.edu.au
    User YOUR_USERNAME
    IdentityFile ~/.ssh/bunya_ed25519
    Port 22
    ServerAliveInterval 60
```

**MFA Note:** If DUO fails, wait one hour before retrying.  
*Source: [Bunya-User-Guide.md](https://github.com/UQ-RCC/hpc-docs/blob/main/guides/Bunya-User-Guide.md)*

---

## 2. Storage

| Path | Purpose | Quota | Purge |
|------|---------|-------|-------|
| `/home/$USER` | Software, configs | GB + file count | Never |
| `/scratch/user/$USER` | **Job I/O (MUST run here)** | Quota-bound | **90 days** (since Nov 2025) |
| `$TMPDIR` | Job-local temp | Per-job | Auto-deleted at job end |
| `/QRISdata/QNNNN` | RDM storage | — | Never |

*Source: [Bunya-User-Guide.md § Storage](https://github.com/UQ-RCC/hpc-docs/blob/main/guides/Bunya-User-Guide.md)*  
*Source: [Bunya-UserData-Guide.md](https://github.com/UQ-RCC/hpc-docs/blob/main/guides/Bunya-UserData-Guide.md)*

**Key rules:**
- Jobs MUST be submitted from `/scratch`, NOT `/home` or `/QRISdata`
- Software installed in `/home` or `/scratch`; NOT on RDM
- Check quotas: `rquota`

---

## 3. Software & Conda

**Module to load:** `miniforge/26.1.0-0` (latest per docs)

```bash
module load miniforge/26.1.0-0
source $ROOTMINIFORGE/etc/profile.d/conda.sh
```

**CRITICAL WARNING:** NEVER run `conda init`. Do NOT add conda initialization to `.bashrc`.  
If `(base)` appears in your prompt, run `conda init --reverse` to clean `.bashrc`.  
Having conda in `.bashrc` **breaks onBunya and may cause login issues.**  
*Source: [conda-environment.md](https://github.com/UQ-RCC/hpc-docs/blob/main/guides/conda-environment.md)*

**Environment creation MUST be done on a COMPUTE NODE, not the login node.**  
Login node processes will be killed.  
*Source: [conda-environment.md](https://github.com/UQ-RCC/hpc-docs/blob/main/guides/conda-environment.md)*

**CPU architecture:** Build on `epyc3` nodes for maximum portability.  
Software built on `epyc4` will NOT run on `epyc3`.  
*Source: [conda-environment.md](https://github.com/UQ-RCC/hpc-docs/blob/main/guides/conda-environment.md)*

---

## 4. SLURM Job Submission

### Partitions & QoS

| Partition | QoS | GPU | Max GPUs | Walltime | CPU Limit |
|-----------|-----|-----|----------|----------|-----------|
| `gpu_cuda` | `gpu` | H100, A100, L40, L40s | 4 | 1 week | 256 |
| `gpu_sxm` | `sxm` | H100 SXM5 | 4 | — | 192 |
| `gpu_rocm` | `gpu` | MI210, MI300x | 4 | 1 week | 256 |
| `general` | `normal` | — | 0 | 2 weeks | 1536 |
| `general` | `debug` | — | 4 | 1 hour | 1536 |

*Source: [Bunya-User-Guide.md § SLURM](https://github.com/UQ-RCC/hpc-docs/blob/main/guides/Bunya-User-Guide.md)*

### GPU Types

| GPU | Nodes | Per Node | VRAM | `--gres` Flag |
|-----|-------|----------|------|---------------|
| H100 SXM5 | bun117-120 | 4 | 80GB | `gpu:h100:4` (needs `sxm` QoS) |
| H100 PCIE | bun071-076,116 | 3 | 80GB | `gpu:h100:3` |
| L40s | bun124-125 | 3 | 48GB | `gpu:l40s:3` |
| A100 | bun003,068 | 3 or 2 | 80GB | `gpu:a100:3` |
| MI300x | bun144-145 | 8 | 192GB | `gpu:mi300x:4` |

*Source: [Bunya-User-Guide.md § Hardware](https://github.com/UQ-RCC/hpc-docs/blob/main/guides/Bunya-User-Guide.md)*  
*Source: [BunyaResourceDistribution](https://github.com/UQ-RCC/hpc-docs/blob/main/guides/BunyaResourceDistribution.md)*

### Example SLURM Script (H100 PCIE, single GPU)
```bash
#!/bin/bash --login
#SBATCH --partition=gpu_cuda
#SBATCH --qos=gpu
#SBATCH --gres=gpu:h100:1   # the pipeline is single-GPU (device_map={"":0})
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=500G
#SBATCH --time=12:00:00
#SBATCH --account=a_YOURGROUP  # <<< find with: groups
#SBATCH -o slurm-%j.out
#SBATCH -e slurm-%j.err
srun python run_pipeline.py
```

### Find Your Account String
```bash
groups | tr ' ' '\n' | grep '^a_'
```

### Job Monitoring
```bash
squeue --me                        # your jobs
squeue -o "%.18i %.9P %.8j %.8u %.8T %.10M %.6D %.4C %R"  # all jobs
scancel JOBID                      # cancel
sacct -p -a -S now-48hours --format JobID,State,Elapsed,MaxRSS -u $USER  # history
```

*Source: [Bunya-User-Guide.md § Monitoring](https://github.com/UQ-RCC/hpc-docs/blob/main/guides/Bunya-User-Guide.md)*

---

## 5. Hardware Specifications

**CPU Nodes (113 total):**
- EPYC3 Milan (59 nodes): 192 threads, 96 physical cores, up to 2TB RAM
- EPYC4 Genoa (51+18=69 nodes): 192 threads, 96 physical cores, up to 1.5TB RAM
- High-memory EPYC3 (3 nodes: bun006-008): 192 threads, **4TB RAM**

**GPU Nodes:** See GPU Types table above.

*Source: [Bunya-User-Guide.md § Hardware](https://github.com/UQ-RCC/hpc-docs/blob/main/guides/Bunya-User-Guide.md)*

---

## 6. Interactive Jobs (for building/testing)

```bash
salloc --nodes=1 --ntasks-per-node=1 --cpus-per-task=4 --mem=20G \
       --time=01:00:00 --partition=general --qos=debug \
       --account=a_YOURGROUP \
       srun --export=PATH,TERM,HOME,LANG --pty /bin/bash -l
```

Use `--constraint=epyc3` for portable software builds.  
*Source: [Bunya-User-Guide.md § Interactive](https://github.com/UQ-RCC/hpc-docs/blob/main/guides/Bunya-User-Guide.md)*

---

## 7. OS Environment

- **OS:** Rocky Linux 9.7 (Blue Onyx)
- **Kernel:** 5.14.0-611.54.1.el9_7.x86_64
- **Filesystem:** GPFS (`/scratch`, `/home`)
- **Package manager:** `dnf` (not `apt`)
- **Containers:** Apptainer (NOT on login nodes; `sandbox` mode unsupported on GPFS)
