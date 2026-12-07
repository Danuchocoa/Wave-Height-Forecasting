#!/usr/bin/env python3
"""
env_check.py — Comprehensive environment check for Bunya login node.
Run BEFORE sbatch to catch all dependency/config/data issues.

Usage:
  source ~/.bashrc
  conda activate deepseek_env
  python scripts/env_check.py
"""

import sys, os, warnings
warnings.filterwarnings("ignore")

# M4: portable scratch root (local/CI can point at a staged directory)
SCRATCH = os.environ.get("IMOS_SCRATCH",
                         f"/scratch/user/{os.environ.get('USER', 'unknown')}/imos_wave")

print("=" * 65)
print("IMOS PIPELINE — ENVIRONMENT CHECK")
print("=" * 65)
print(f"Scratch root: {SCRATCH}")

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
        print(f"      (expected on login node — GPU available on gpu_cuda)")
    torch_ok = True
except ImportError as e:
    print(f"      [FAIL] PyTorch not importable: {e}")
    torch_ok = False

# ── 4. HuggingFace ecosystem + model-family extras ────────────────
print(f"\n[ 4] HuggingFace ecosystem:")
HF = {
    "transformers": "transformers",
    "peft":         "peft",
    "bitsandbytes": "bitsandbytes",
    "accelerate":   "accelerate",
    "tokenizers":   "tokenizers",
    "safetensors":  "safetensors",
    # multi-model extras (foundation-model adapters; warn-only)
    "uni2ts":       "uni2ts",
    "einops":       "einops",
    "protobuf":     "protobuf",
    "pynvml":       "pynvml",
    "timesfm":      "timesfm",
}
hf_ok = True
for imp, pkg in HF.items():
    try:
        mod = __import__(imp)
        print(f"      [OK] {pkg:20s} {getattr(mod,'__version__','?')}")
    except ImportError:
        print(f"      [WARN] {pkg:20s} not found (needed for foundation-model training)")
        hf_ok = False
# chronos-forecasting installs as the top-level "chronos" package — verify
# the actual Chronos2Pipeline symbol (the PyPI "chronos" package is unrelated)
try:
    from chronos import Chronos2Pipeline  # noqa: F401
    print(f"      [OK] chronos-forecasting   (Chronos2Pipeline importable)")
except Exception:
    print(f"      [WARN] chronos-forecasting   not found (Chronos-2 runs will fail fast)")
    hf_ok = False

# ── 5. Filesystem check ──────────────────────────────────────────
print(f"\n[ 5] Filesystem:")
files = {
    "CSV data":         f"{SCRATCH}/cleaned_data_merged.csv",
    "Pipeline":         f"{SCRATCH}/src/run_pipeline.py",
    "Driver":           f"{SCRATCH}/src/run_experiments.py",
    "Experiment matrix": f"{SCRATCH}/config/experiments.yaml",
    "SLURM script":     f"{SCRATCH}/scripts/run_job.slurm",
}
files_ok = True
for label, path in files.items():
    if os.path.exists(path):
        size_b = os.path.getsize(path)
        if size_b >= 1e6:
            print(f"      [OK] {label:15s} ({size_b/1e6:.1f} MB)")
        else:
            print(f"      [OK] {label:15s} ({size_b/1e3:.0f} KB)")
    else:
        print(f"      [FAIL] {label:15s} MISSING: {path}")
        files_ok = False

# ── 6. Data integrity ────────────────────────────────────────────
# P5: sample only (nrows) — this runs on the LOGIN NODE where heavy pandas
# processes get killed; the full-data checks live in smoke_test.py (run under
# a general/debug salloc).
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
        if whth_ok == 0:
            print(f"      NOTE: the first rows are the Gladstone moorings, which carry "
                  f"no WHTH by design — full-data WHTH counts are checked in smoke_test")
        data_ok = True
else:
    data_ok = False

# ── 7. Pipeline import test ──────────────────────────────────────
print(f"\n[ 7] Pipeline import:")
sys.path.insert(0, f"{SCRATCH}/src")
try:
    from run_pipeline import (
        FEATURE_BASE, DIR_VARS, LAGS, SEQ_LEN, PATCH_SIZE, BUFFER,
        load_and_impute, engineer_features, physics_correct,
        SeqDataset, valid_window_starts, build_te_meta,
    )
    from run_experiments import load_experiments, RunSpec
    from models import MODEL_REGISTRY
    print(f"      [OK] All pipeline symbols imported")
    # FEATURE_BASE holds 9 groups; engineer_features expands them to the full
    # 35-column matrix (the real column count is verified in smoke_test)
    print(f"      Config: SEQ_LEN={SEQ_LEN} PATCH={PATCH_SIZE} FEATURE_GROUPS={len(FEATURE_BASE)} (expands to 35 columns)")
    print(f"      Model families: {sorted(MODEL_REGISTRY)}")
    pipeline_ok = True
except Exception as e:
    print(f"      [FAIL] {e}")
    pipeline_ok = False

# ── 7b. Experiment matrix (fast local version of verify_matrix --offline) ──
print(f"\n[7b] Experiment matrix:")
try:
    import yaml
    cfg = yaml.safe_load(open(f"{SCRATCH}/config/experiments.yaml"))
    runs = cfg["runs"]
    models = {}
    for r in runs:
        models.setdefault(r["model_key"], []).append(r)
    req = ["google/timesfm-3.0-pytorch", "amazon/chronos-2",
           "ChengShengchuan/moirai-2.0-R-small", "Qwen/Qwen3-8B",
           "meta-llama/Llama-3.1-8B-Instruct"]
    ids = [r["model_id"] for r in runs]
    ok = (len(runs) == 18 and len(models) == 6
          and all(len(v) >= 3 for v in models.values())
          and all(m in ids for m in req))
    print(f"      {'[OK]' if ok else '[FAIL]'} {len(runs)} runs, {len(models)} models, "
          f">=3 hp each, exact hub IDs")
    matrix_ok = ok
except Exception as e:
    print(f"      [FAIL] {e}")
    matrix_ok = False

# ── 8. Disk space ────────────────────────────────────────────────
print(f"\n[ 8] Disk space:")
import subprocess
try:
    result = subprocess.run(["rquota"], capture_output=True, text=True, timeout=10)
    # Print last few lines
    for line in result.stdout.strip().split("\n")[-4:]:
        print(f"      {line}")
except Exception:
    print(f"      (rquota not available — check manually)")

# ── FINAL VERDICT ────────────────────────────────────────────────
print(f"\n{'='*65}")
all_ok = core_ok and torch_ok and files_ok and data_ok and pipeline_ok and matrix_ok
checks = [
    ("Core packages",      core_ok),
    ("PyTorch",            torch_ok),
    ("HF ecosystem",       hf_ok,     "optional"),
    ("Filesystem",         files_ok),
    ("Data integrity",     data_ok),
    ("Pipeline import",    pipeline_ok),
    ("Experiment matrix",  matrix_ok),
]
for label, ok, *extra in checks:
    tag = "[OK]" if ok else "[FAIL]" if not extra else "[WARN]"
    print(f"  {tag} {label}")
print(f"{'='*65}")

if all_ok:
    print("ALL CRITICAL CHECKS PASSED — ready to sbatch")
    sys.exit(0)
else:
    print("FIX FAILED CHECKS before submitting job")
    sys.exit(1)
