#!/usr/bin/env python3
"""
env_check_colab.py — Environment check for the Google Colab notebook.
Colab adaptation of hpc/scripts/env_check.py (Bunya login node version).

Differences from the HPC original:
  * honours IMOS_SCRATCH (default /content/imos) instead of the hardcoded
    /scratch/user/$USER/imos_wave path;
  * checks hpc/src/run_pipeline.py instead of the SLURM script;
  * replaces `rquota` with shutil.disk_usage("/content") (Drive quota is a
    separate Google limit, not visible from the VM).

Run BEFORE training to catch dependency/config/data issues.
"""

import sys, os, shutil, warnings
warnings.filterwarnings("ignore")

print("=" * 65)
print("IMOS PIPELINE — ENVIRONMENT CHECK (Colab)")
print("=" * 65)

# ── 1. Python version ────────────────────────────────────────────
print(f"\n[ 1] Python: {sys.version.split()[0]}")
print(f"      Executable: {sys.executable}")

# ── 2. Core packages ─────────────────────────────────────────────
print(f"\n[ 2] Core packages:")
CORE = {
    "numpy":       "numpy",
    "pandas":      "pandas",
    "scipy":       "scipy",
    "matplotlib":  "matplotlib",
    "seaborn":     "seaborn",
    "sklearn":     "scikit-learn",
    "statsmodels": "statsmodels",
}
core_ok = True
for imp, pkg in CORE.items():
    try:
        mod = __import__(imp)
        print(f"      [OK] {pkg:20s} {getattr(mod,'__version__','?')}")
    except ImportError:
        print(f"      [FAIL] {pkg:20s} NOT INSTALLED")
        core_ok = False

# ── 3. PyTorch & CUDA ────────────────────────────────────────────
print(f"\n[ 3] PyTorch & CUDA:")
try:
    import torch
    print(f"      [OK] PyTorch {torch.__version__}")
    print(f"      CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            print(f"      GPU {i}: {p.name} ({p.total_memory/1e9:.1f} GB)")
    else:
        print(f"      (no GPU in this runtime — set Runtime -> Change runtime")
        print(f"       type -> A100 GPU for the full paper run)")
    torch_ok = True
except ImportError as e:
    print(f"      [FAIL] PyTorch not importable: {e}")
    torch_ok = False

# ── 4. HuggingFace ecosystem ─────────────────────────────────────
print(f"\n[ 4] HuggingFace ecosystem:")
HF = {
    "transformers": "transformers",
    "peft":         "peft",
    "bitsandbytes": "bitsandbytes",
    "accelerate":   "accelerate",
    "tokenizers":   "tokenizers",
    "safetensors":  "safetensors",
}
hf_ok = True
for imp, pkg in HF.items():
    try:
        mod = __import__(imp)
        print(f"      [OK] {pkg:20s} {getattr(mod,'__version__','?')}")
    except ImportError:
        print(f"      [WARN] {pkg:20s} not found (only needed for --model llama)")
        hf_ok = False

# ── 5. Filesystem check ──────────────────────────────────────────
print(f"\n[ 5] Filesystem:")
SCRATCH = os.environ.get("IMOS_SCRATCH", "/content/imos")
files = {
    "CSV data":     f"{SCRATCH}/cleaned_data_merged.csv",
    "Pipeline":     f"{SCRATCH}/hpc/src/run_pipeline.py",
    "This script":  f"{SCRATCH}/hpc/scripts/env_check_colab.py",
}
files_ok = True
for label, path in files.items():
    if os.path.exists(path):
        size_mb = os.path.getsize(path) / 1e6
        print(f"      [OK] {label:15s} ({size_mb:.1f} MB)")
    else:
        print(f"      [FAIL] {label:15s} MISSING: {path}")
        files_ok = False

# ── 6. Data integrity ────────────────────────────────────────────
# Sampled only (nrows) — the full-data checks live in smoke_test_colab.py.
print(f"\n[ 6] Data integrity (sampled):")
csv_path = f"{SCRATCH}/cleaned_data_merged.csv"
if os.path.exists(csv_path):
    import pandas as pd
    df = pd.read_csv(csv_path, nrows=5000, low_memory=False, na_values=[""])
    required_cols = ["TIME", "WHTH", "WHTE", "WMSH", "WWSH", "WPPE", "DEPTH"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        print(f"      [FAIL] Missing columns: {missing}")
        data_ok = False
    else:
        print(f"      [OK] All {len(required_cols)} required columns present (sampled 5,000 rows)")
        whth_ok = df["WHTH"].notna().sum()
        print(f"      Sampled rows: {len(df):,}")
        print(f"      WHTH non-null (sample): {whth_ok:,} ({100*whth_ok/len(df):.1f}%)")
        data_ok = True
else:
    data_ok = False

# ── 7. Pipeline import test ──────────────────────────────────────
print(f"\n[ 7] Pipeline import:")
sys.path.insert(0, f"{SCRATCH}/hpc/src")
try:
    from run_pipeline import (
        FEATURE_BASE, DIR_VARS, LAGS, SEQ_LEN, PATCH_SIZE, BUFFER,
        load_and_impute, engineer_features, physics_correct,
        SeqDataset, FastPatchTransformer,
    )
    print(f"      [OK] All pipeline symbols imported")
    print(f"      Config: SEQ_LEN={SEQ_LEN} PATCH={PATCH_SIZE} FEATURES={len(FEATURE_BASE)}")
    pipeline_ok = True
except Exception as e:
    print(f"      [FAIL] {e}")
    pipeline_ok = False

# ── 8. Disk space ────────────────────────────────────────────────
print(f"\n[ 8] Disk space:")
try:
    usage = shutil.disk_usage("/content")
    print(f"      /content: {usage.free/1e9:.1f} GB free of {usage.total/1e9:.1f} GB")
    print(f"      (Google Drive quota is separate — check drive.google.com/settings/storage)")
except Exception:
    print(f"      (disk_usage not available — check manually)")

# ── FINAL VERDICT ────────────────────────────────────────────────
print(f"\n{'='*65}")
all_ok = core_ok and torch_ok and files_ok and data_ok and pipeline_ok
checks = [
    ("Core packages",      core_ok),
    ("PyTorch",            torch_ok),
    ("HF ecosystem",       hf_ok,     "optional"),
    ("Filesystem",         files_ok),
    ("Data integrity",     data_ok),
    ("Pipeline import",    pipeline_ok),
]
for label, ok, *extra in checks:
    tag = "[OK]" if ok else "[FAIL]" if not extra else "[WARN]"
    print(f"  {tag} {label}")
print(f"{'='*65}")

if all_ok:
    print("ALL CRITICAL CHECKS PASSED — ready to train")
    sys.exit(0)
else:
    print("FIX FAILED CHECKS before training")
    sys.exit(1)
