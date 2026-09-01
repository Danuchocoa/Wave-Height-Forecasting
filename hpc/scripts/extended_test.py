#!/usr/bin/env python3
"""
extended_test.py — Deep pipeline verification for Bunya (login node or a
general/debug salloc). Exercises the REAL pipeline functions: GBR training,
atomic checkpoint I/O, batch integrity, physics edge cases, VRAM estimate,
SLURM script validation. Run AFTER env_check.py + smoke_test.py pass.

Usage:
  python scripts/extended_test.py
"""

import sys, os, time, warnings, math
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

# M4: portable scratch root (CI/local can point at a temp dir)
SCRATCH = os.environ.get("IMOS_SCRATCH", f"/scratch/user/{os.environ.get('USER', 'unknown')}/imos_wave")
sys.path.insert(0, f"{SCRATCH}/src")

from run_pipeline import (
    SEQ_LEN, BUFFER, WINDOW_MAX_STEP_H,
    physics_correct, SeqDataset, FastPatchTransformer, valid_window_starts,
    load_and_impute, engineer_features, Logger, _atomic_save,
    GradientBoostingRegressor, StandardScaler,
    r2_score, mean_squared_error,
)
import torch
from torch.utils.data import DataLoader
import torch.nn as nn

t_total = time.time()
LOG = Logger()
failures = []
def check(cond, label):
    print(f"  [{'OK' if cond else 'FAIL'}] {label}")
    if not cond:
        failures.append(label)

print("=" * 65)
print("IMOS PIPELINE — EXTENDED VERIFICATION")
print("=" * 65)

# ══════════════════════════════════════════════════════════════════
# A. Real data pipeline (load -> engineer -> windows)
# ══════════════════════════════════════════════════════════════════
print("\n[A] Real pipeline stages (load_and_impute + engineer_features)...")
df, stats = load_and_impute(f"{SCRATCH}/cleaned_data_merged.csv", LOG)
feats_df, feat_cols, whth_ref, blocks = engineer_features(df, LOG)
N = len(feats_df); s80, s90 = int(0.80*N), int(0.90*N)
X_all = feats_df[feat_cols].values.astype(np.float32)
y_all = feats_df["WHTH_target"].values.astype(np.float32)
X_train, y_train = X_all[:s80], y_all[:s80]
X_val,   y_val   = X_all[s80+BUFFER:s90], y_all[s80+BUFFER:s90]
X_test,  y_test  = X_all[s90+BUFFER:], y_all[s90+BUFFER:]
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s   = scaler.transform(X_val)
X_test_s  = scaler.transform(X_test)
tr = valid_window_starts(blocks, 0, s80, feats_df.index)
va = valid_window_starts(blocks, s80+BUFFER, s90, feats_df.index) - (s80+BUFFER)
te = valid_window_starts(blocks, s90+BUFFER, N, feats_df.index) - (s90+BUFFER)
n_feat = X_train_s.shape[1]
check(N > 1000 and len(blocks) >= 1, f"{N:,} samples, {len(feat_cols)} features, {len(blocks)} moorings")
check(len(tr) > 100 and len(va) > 0 and len(te) > 0,
      f"windows tr={len(tr):,} va={len(va):,} te={len(te):,}")

# contiguity regression
d = feats_df.index.to_series().diff().dt.total_seconds().to_numpy(dtype=float) / 3600.0
starts_g = np.concatenate([tr, va + (s80+BUFFER), te + (s90+BUFFER)])
steps = np.concatenate([d[s+1:s+SEQ_LEN] for s in starts_g])
check(np.nanmax(steps) <= WINDOW_MAX_STEP_H,
      f"contiguity: max within-window step {np.nanmax(steps):.2f} h <= {WINDOW_MAX_STEP_H} h")

# ══════════════════════════════════════════════════════════════════
# B. GBR training test (sklearn — fast on a small subset)
# ══════════════════════════════════════════════════════════════════
print("\n[B] GBR baseline training (small subset)...")
t0 = time.time()
gbr = GradientBoostingRegressor(n_estimators=50, max_depth=4, random_state=42)
subset_n = min(5000, len(X_train_s))
gbr.fit(X_train_s[:subset_n], y_train[:subset_n])
gbr_preds = gbr.predict(X_test_s[:1000])
rmse_g = np.sqrt(mean_squared_error(y_test[:1000], gbr_preds))
r2_g = r2_score(y_test[:1000], gbr_preds)
check(np.isfinite(rmse_g), f"GBR RMSE={rmse_g:.4f}m R2={r2_g:.4f} [{time.time()-t0:.1f}s]")
imp = pd.DataFrame({"feature": feat_cols, "importance": gbr.feature_importances_}).sort_values("importance", ascending=False)
print(f"  Top feature: {imp.iloc[0]['feature']} ({imp.iloc[0]['importance']:.4f})")
if "delta_H" in imp["feature"].values:
    rank = imp["feature"].tolist().index("delta_H") + 1
    print(f"  delta_H rank: #{rank}/{len(imp)}")

# ══════════════════════════════════════════════════════════════════
# C. Dtype safety (real feature frame)
# ══════════════════════════════════════════════════════════════════
print("\n[C] Dtype safety check...")
bad_cols = []
for c in feat_cols:
    if c in feats_df.columns:
        try:
            feats_df[c].astype(np.float32)
        except (ValueError, TypeError):
            bad_cols.append((c, feats_df[c].dtype))
check(not bad_cols, f"all {len(feat_cols)} feature columns numeric" if not bad_cols else f"non-numeric: {bad_cols}")
nan_cols = [c for c in feat_cols if feats_df[c].isna().any()]
check(not nan_cols, "no NaN in any feature column" if not nan_cols else f"NaN in: {nan_cols}")

# ══════════════════════════════════════════════════════════════════
# D. Atomic checkpoint I/O test (_atomic_save)
# ══════════════════════════════════════════════════════════════════
print("\n[D] Atomic checkpoint I/O test...")
device = torch.device("cpu")
model = FastPatchTransformer(n_feat).to(device)
ckpt_dir = f"{SCRATCH}/checkpoints"
os.makedirs(ckpt_dir, exist_ok=True)
ckpt_path = os.path.join(ckpt_dir, "_test_ckpt.pt")
_atomic_save({"epoch": 0, "model": model.state_dict(), "best_val": 0.123}, ckpt_path)
check(not os.path.exists(ckpt_path + ".tmp"), "no .tmp residue after atomic save")
loaded = torch.load(ckpt_path, weights_only=True)
model.load_state_dict(loaded["model"])
check(loaded["best_val"] == 0.123, "checkpoint value roundtrip")
os.remove(ckpt_path)

# ══════════════════════════════════════════════════════════════════
# E. Physics correction edge cases
# ══════════════════════════════════════════════════════════════════
print("\n[E] Physics correction edge cases...")
test_cases = [
    (-0.5, 6.0, 28.0, 2.0, "negative -> clip to 0"),
    (50.0, 6.0, 28.0, 2.0, "exceeds McCowan (0.78*28=21.84) -> clip"),
    (100.0, 5.0, 5.0, 3.0, "extreme -> multiple clips"),
    (2.0, 0.3, 28.0, 2.0, "period too low -> skip steepness check"),
    (2.0, 6.0, 28.0, 2.0, "normal -> no violations"),
    (2.0, 6.0, 28.0, 0.2, "jump >1.5m -> smooth clip"),
]
passed = 0
for whth_pred, pp, d_, prev, desc in test_cases:
    c, v = physics_correct(whth_pred, peak_period=pp, depth=d_, whth_current=prev)
    ok = "OK" if (whth_pred < 0 and c >= 0) or (whth_pred > 0.78*d_ and c <= 0.78*d_) or (whth_pred > 0 and v == 0) else "CHECK"
    if ok == "OK": passed += 1
    print(f"  {desc:50s} -> {whth_pred:.1f}->{c:.2f}m ({v}v) [{ok}]")
check(passed == len(test_cases), f"{passed}/{len(test_cases)} edge cases handled")

# ══════════════════════════════════════════════════════════════════
# F. Batch dimension consistency (station-aware windows)
# ══════════════════════════════════════════════════════════════════
print("\n[F] Batch dimension consistency (valid windows)...")
for bs in [1, 4, 8, 16, 32, 64, 128]:
    ds = SeqDataset(X_train_s, y_train, valid=tr)
    dl = DataLoader(ds, min(bs, len(ds)), shuffle=False, drop_last=True)
    for x, y in dl:
        assert x.shape == (min(bs, len(ds)), SEQ_LEN, n_feat), \
            f"Expected ({min(bs,len(ds))},{SEQ_LEN},{n_feat}), got {x.shape}"
        assert y.shape == (min(bs, len(ds)),), f"Expected ({min(bs,len(ds))},), got {y.shape}"
        break
print(f"  7 batch sizes (1,4,8,16,32,64,128) all consistent [OK]")

# ══════════════════════════════════════════════════════════════════
# G. VRAM estimate for full H100 run
# ══════════════════════════════════════════════════════════════════
print("\n[G] VRAM estimation for H100 run...")
import gc
fpt_params = sum(p.numel() for p in model.parameters())
fpt_mem_mb = fpt_params * 4 / 1e6
print(f"  FPT: {fpt_params:,} params ~ {fpt_mem_mb:.0f} MB (fp32)")
llama_params_4bit = 8e9 * 0.5 / 1e6
lora_params = 42e6 * 2 / 1e6
act_mem = 128 * 48 * 4096 * 2 / 1e6
llama_total = llama_params_4bit + lora_params + act_mem
print(f"  Llama-8B (4-bit) total est: ~ {llama_total:.0f} MB")
h100_vram = 80 * 1  # single-GPU pipeline
print(f"  H100 available (1 GPU): {h100_vram} GB ({h100_vram*1000:.0f} MB)")
if llama_total < h100_vram * 1000 * 0.8:
    print(f"  [OK] VRAM sufficient ({llama_total/h100_vram/10:.1f}% of 1 GPU)")
else:
    print(f"  [WARN] Might be tight — reduce --llama_batch_size if OOM")

# ══════════════════════════════════════════════════════════════════
# H. SLURM script validation (incl. S1 security regression)
# ══════════════════════════════════════════════════════════════════
print("\n[H] SLURM script validation...")
slurm_path = f"{SCRATCH}/scripts/run_job.slurm"
if os.path.exists(slurm_path):
    with open(slurm_path) as f:
        slurm = f.read()
    checks_slurm = {
        "account set":        "--account=" in slurm,
        "partition gpu_cuda": "--partition=gpu_cuda" in slurm,
        "miniforge module":   "module load miniforge" in slurm,
        "conda.sh sourced":   "$ROOTMINIFORGE/etc/profile.d/conda.sh" in slurm,
        "conda activate":     "conda activate deepseek_env" in slurm,
        "srun python":        "srun python" in slurm,
        "input CSV path":     "cleaned_data_merged.csv" in slurm,
        "output path":        "--output" in slurm,
        "NO hf_token in srun": "--hf_token" not in slurm,   # S1: token must never be on a command line
    }
    for check_name, ok in checks_slurm.items():
        print(f"  [{'OK' if ok else 'FAIL'}] {check_name}")
        if not ok:
            failures.append(f"slurm:{check_name}")
else:
    print(f"  [FAIL] SLURM script not found: {slurm_path}")
    failures.append("slurm:file-missing")

# ══════════════════════════════════════════════════════════════════
# FINAL VERDICT
# ══════════════════════════════════════════════════════════════════
elapsed = time.time() - t_total
print("\n" + "=" * 65)
if failures:
    print(f"EXTENDED VERIFICATION FAILED ({len(failures)}): {failures}")
    sys.exit(1)
print(f"EXTENDED VERIFICATION COMPLETE ({elapsed:.1f}s)")
print(f"Stages: A-data B-GBR C-dtypes D-atomic-ckpt E-physics F-batch G-VRAM H-SLURM")
print("=" * 65)
print("\nFULL VERIFICATION WORKFLOW:")
print("  1. python scripts/env_check.py        — deps, files, imports  (5s)")
print("  2. python scripts/smoke_test.py       — pipeline flow test    (60s)")
print("  3. python scripts/extended_test.py    — deep verification     (60s)")
print("  4. sbatch scripts/run_job.slurm       — full GPU training")
