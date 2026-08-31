#!/usr/bin/env python3
"""
extended_test.py — Deep pipeline verification for Bunya LOGIN NODE.
Tests GBR training, checkpoint I/O, batch integrity, edge cases, memory estimation.
Run AFTER env_check.py + smoke_test.py pass.

Usage:
  python scripts/extended_test.py
"""

import sys, os, time, warnings, json, math
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

SCRATCH = f"/scratch/user/{os.environ['USER']}/imos_wave"
sys.path.insert(0, f"{SCRATCH}/src")

from run_pipeline import (
    FEATURE_BASE, DIR_VARS, LAGS, SEQ_LEN, PATCH_SIZE, BUFFER,
    physics_correct, SeqDataset, FastPatchTransformer,
    GradientBoostingRegressor, StandardScaler,
    r2_score, mean_squared_error,
)
import torch
from torch.utils.data import DataLoader
import torch.nn as nn

t_total = time.time()

print("=" * 65)
print("IMOS PIPELINE — EXTENDED VERIFICATION")
print("=" * 65)

# ══════════════════════════════════════════════════════════════════
# A. Full data pipeline (replicates smoke_test for independence)
# ══════════════════════════════════════════════════════════════════
print("\n[A] Loading & engineering features...")
G=9.81; EPS=1e-8
df = pd.read_csv(f"{SCRATCH}/cleaned_data_merged.csv", low_memory=False, na_values=[""])
df["TIME"] = pd.to_datetime(df["TIME"], errors="coerce")
df = df.set_index("TIME").sort_index()

whth_2h = df["WHTH"].resample("2h").mean()
feats = df[[c for c in FEATURE_BASE if c in df.columns]].resample("2h").mean()
for v in ["WHTE","WMSH"]:
    if v in df.columns and v not in feats.columns: feats[v]=df[v].resample("2h").mean()
if "WHTE" in feats.columns and "WMSH" in feats.columns:
    wmsh_s=feats["WMSH"].clip(lower=EPS)
    feats["delta_H"]=((feats["WHTE"]-whth_2h.reindex(feats.index))/wmsh_s).clip(-0.5,2.0)
    feats=feats.drop(columns=["WHTE","WMSH"],errors="ignore")
for dv in DIR_VARS:
    if dv in df.columns:
        s=df[dv].resample("2h").mean()
        feats[f"{dv}_sin"]=np.sin(np.deg2rad(s.fillna(0)))
        feats[f"{dv}_cos"]=np.cos(np.deg2rad(s.fillna(0)))
feats["hour_sin"]=np.sin(2*np.pi*feats.index.hour/24)
feats["hour_cos"]=np.cos(2*np.pi*feats.index.hour/24)
feats["doy_sin"]=np.sin(2*np.pi*feats.index.dayofyear/365.25)
feats["doy_cos"]=np.cos(2*np.pi*feats.index.dayofyear/365.25)
for lag in LAGS: feats[f"WHTH_lag{lag}"]=whth_2h.shift(lag)
wp=whth_2h.shift(1)
feats["WHTH_roll_mean_6h"]=wp.rolling(3,min_periods=1).mean()
feats["WHTH_roll_std_12h"]=wp.rolling(6,min_periods=1).std()
feats["WHTH_roll_max_24h"]=wp.rolling(12,min_periods=1).max()
feats["WHTH_target"]=whth_2h.shift(-1); feats=feats.dropna()
feat_cols=[c for c in feats.columns if c!="WHTH_target"]

N=len(feats); s80,s90=int(0.80*N),int(0.90*N)
X_all=feats[feat_cols].values.astype(np.float32); y_all=feats["WHTH_target"].values.astype(np.float32)
X_train,y_train=X_all[:s80],y_all[:s80]
X_val,y_val=X_all[s80+BUFFER:s90],y_all[s80+BUFFER:s90]
X_test,y_test=X_all[s90+BUFFER:],y_all[s90+BUFFER:]
scaler=StandardScaler(); X_train_s=scaler.fit_transform(X_train); X_val_s=scaler.transform(X_val); X_test_s=scaler.transform(X_test)
train_ds=SeqDataset(X_train_s,y_train); val_ds=SeqDataset(X_val_s,y_val); test_ds=SeqDataset(X_test_s,y_test)
n_feat=X_train_s.shape[1]
print(f"  Data: {len(feats):,} samples, {len(feat_cols)} features [OK]")

# ══════════════════════════════════════════════════════════════════
# B. GBR training test (sklearn on login node — fast)
# ══════════════════════════════════════════════════════════════════
print("\n[B] GBR baseline training (small subset)...")
t0 = time.time()
gbr = GradientBoostingRegressor(n_estimators=50, max_depth=4, random_state=42)
subset_n = min(5000, len(X_train_s))
gbr.fit(X_train_s[:subset_n], y_train[:subset_n])
gbr_preds = gbr.predict(X_test_s[:1000])
rmse_g = np.sqrt(mean_squared_error(y_test[:1000], gbr_preds))
r2_g = r2_score(y_test[:1000], gbr_preds)
print(f"  GBR RMSE={rmse_g:.4f}m R2={r2_g:.4f} [{time.time()-t0:.1f}s] [OK]")

# Feature importance
imp = pd.DataFrame({"feature":feat_cols,"importance":gbr.feature_importances_}).sort_values("importance",ascending=False)
print(f"  Top feature: {imp.iloc[0]['feature']} ({imp.iloc[0]['importance']:.4f})")
if "delta_H" in imp["feature"].values:
    rank = imp["feature"].tolist().index("delta_H") + 1
    print(f"  delta_H rank: #{rank}/{len(imp)} [OK]")

# ══════════════════════════════════════════════════════════════════
# C. DataFrame check: no string-dtype columns in numeric features
# ══════════════════════════════════════════════════════════════════
print("\n[C] Dtype safety check...")
bad_cols = []
for c in feat_cols:
    if c in feats.columns:
        try:
            # Try float conversion
            feats[c].astype(np.float32)
        except (ValueError, TypeError):
            bad_cols.append((c, feats[c].dtype))
if bad_cols:
    print(f"  [WARN] Non-numeric columns found:")
    for c, dt in bad_cols:
        print(f"    {c}: {dt}")
else:
    print(f"  All {len(feat_cols)} feature columns are numeric [OK]")

# NaN check
nan_cols = [c for c in feat_cols if feats[c].isna().any()]
if nan_cols:
    print(f"  [WARN] Columns with NaN: {nan_cols}")
else:
    print(f"  No NaN values in any feature column [OK]")

# ══════════════════════════════════════════════════════════════════
# D. Model checkpoint I/O test
# ══════════════════════════════════════════════════════════════════
print("\n[D] Checkpoint I/O test...")
device = torch.device("cpu")
model = FastPatchTransformer(n_feat).to(device)
ckpt_dir = f"{SCRATCH}/checkpoints"
os.makedirs(ckpt_dir, exist_ok=True)

# Save
ckpt_path = os.path.join(ckpt_dir, "_test_ckpt.pt")
torch.save({
    "epoch": 0,
    "model": model.state_dict(),
    "best_val": 0.123,
}, ckpt_path)
size_kb = os.path.getsize(ckpt_path) / 1024
print(f"  Saved: {ckpt_path} ({size_kb:.0f} KB)")

# Load
loaded = torch.load(ckpt_path, weights_only=True)
model.load_state_dict(loaded["model"])
assert loaded["best_val"] == 0.123, "Checkpoint value mismatch!"

# Cleanup
os.remove(ckpt_path)
print(f"  Loaded + verified + cleaned up [OK]")

# ══════════════════════════════════════════════════════════════════
# E. Physics correction edge cases
# ══════════════════════════════════════════════════════════════════
print("\n[E] Physics correction edge cases...")
test_cases = [
    # (whth_pred, peak_period, depth, whth_prev, expected_behavior)
    (-0.5, 6.0, 28.0, 2.0, "negative -> clip to 0"),
    (50.0, 6.0, 28.0, 2.0, "exceeds McCowan (0.78*28=21.84) -> clip"),
    (100.0, 5.0, 5.0, 3.0, "extreme -> multiple clips"),
    (2.0, 0.3, 28.0, 2.0, "period too low -> skip steepness check"),
    (2.0, 6.0, 28.0, 2.0, "normal -> no violations"),
    (2.0, 6.0, 28.0, 0.2, "jump >1.5m -> smooth clip"),
]
passed = 0
for whth_pred, pp, d, prev, desc in test_cases:
    c, v = physics_correct(whth_pred, peak_period=pp, depth=d, whth_current=prev)
    ok = "OK" if (whth_pred < 0 and c >= 0) or (whth_pred > 0.78*d and c <= 0.78*d) or (whth_pred > 0 and v == 0) else "CHECK"
    if ok == "OK": passed += 1
    print(f"  {desc:50s} -> {whth_pred:.1f}->{c:.2f}m ({v}v) [{ok}]")

print(f"  {passed}/{len(test_cases)} edge cases handled [OK]" if passed==len(test_cases)
      else f"  [WARN] {len(test_cases)-passed} cases failed")

# ══════════════════════════════════════════════════════════════════
# F. Batch dimension consistency
# ══════════════════════════════════════════════════════════════════
print("\n[F] Batch dimension consistency...")
for bs in [1, 4, 8, 16, 32, 64, 128]:
    ds = SeqDataset(X_train_s, y_train)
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
# FPT estimate
fpt_params = sum(p.numel() for p in model.parameters())
fpt_mem_mb = fpt_params * 4 / 1e6  # float32
print(f"  FPT: {fpt_params:,} params ~ {fpt_mem_mb:.0f} MB (fp32)")
print(f"  FPT with batch=128, gradients, optimizer: ~ {fpt_mem_mb*4:.0f} MB")

# Llama estimate
llama_params_4bit = 8e9 * 0.5 / 1e6  # ~8B params at 0.5 bytes each in 4-bit
lora_params = 42e6 * 2 / 1e6  # ~42M trainable at fp16
act_mem = 128 * 48 * 4096 * 2 / 1e6  # batch * seq * hidden * fp16
llama_total = llama_params_4bit + lora_params + act_mem
print(f"  Llama-8B (4-bit): ~ {llama_params_4bit:.0f} MB model")
print(f"  + LoRA adapters: ~ {lora_params:.0f} MB")
print(f"  + Activations:   ~ {act_mem:.0f} MB")
print(f"  Llama total est: ~ {llama_total:.0f} MB")

h100_vram = 80 * 3  # 3 H100s
print(f"  H100 available:  {h100_vram} GB ({h100_vram*1000:.0f} MB)")
if llama_total < h100_vram * 1000 * 0.8:  # 80% safety margin
    print(f"  [OK] VRAM sufficient ({llama_total/h100_vram/10:.1f}% of available)")
else:
    print(f"  [WARN] Might be tight — reduce --llama_batch_size if OOM")

# ══════════════════════════════════════════════════════════════════
# H. SLURM script validation
# ══════════════════════════════════════════════════════════════════
print("\n[H] SLURM script validation...")
slurm_path = f"{SCRATCH}/scripts/run_job.slurm"
if os.path.exists(slurm_path):
    with open(slurm_path) as f:
        slurm = f.read()
    checks_slurm = {
        "account set":        "--account=a_rahimi" in slurm,
        "partition gpu_cuda": "--partition=gpu_cuda" in slurm,
        "qos gpu":            "--qos=gpu" in slurm,
        "gpu request":        "--gres=gpu:h100:3" in slurm or "--gres=gpu:" in slurm,
        "source bashrc":      "source ~/.bashrc" in slurm,
        "conda activate":     "conda activate deepseek_env" in slurm,
        "srun python":        "srun python" in slurm,
        "input CSV path":     "cleaned_data_merged.csv" in slurm,
        "output path":        "--output" in slurm,
    }
    for check, ok in checks_slurm.items():
        print(f"  {'[OK]' if ok else '[FAIL]'} {check}")
    if all(checks_slurm.values()):
        print(f"  All SLURM checks passed [OK]")
    else:
        print(f"  [WARN] Some SLURM checks failed — review scripts/run_job.slurm")
else:
    print(f"  [FAIL] SLURM script not found: {slurm_path}")

# ══════════════════════════════════════════════════════════════════
# FINAL VERDICT
# ══════════════════════════════════════════════════════════════════
elapsed = time.time() - t_total
print(f"\n{'='*65}")
print(f"EXTENDED VERIFICATION COMPLETE ({elapsed:.1f}s)")
print(f"Stages: A-data B-GBR C-dtypes D-checkpoint E-physics F-batch G-VRAM H-SLURM")
print(f"{'='*65}")
print(f"\nFULL VERIFICATION WORKFLOW:")
print(f"  1. python scripts/env_check.py      — deps, files, imports  (5s)")
print(f"  2. python scripts/smoke_test.py     — pipeline flow test    (30s)")
print(f"  3. python scripts/extended_test.py   — deep verification     (30s)")
print(f"  4. sbatch scripts/run_job.slurm     — full GPU training")
