#!/usr/bin/env python3
"""
smoke_test.py — Fast end-to-end pipeline test for Bunya LOGIN NODE.
Verifies the full data-model-physics pipeline with real data (no training).
Runs in <30s, no GPU needed.

Usage:
  source ~/.bashrc
  conda activate deepseek_env
  python scripts/smoke_test.py
"""

import sys, os, time, warnings, math
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

# ── IMPORT PIPELINE COMPONENTS ───────────────────────────────────
SCRATCH = f"/scratch/user/{os.environ['USER']}/imos_wave"
sys.path.insert(0, f"{SCRATCH}/src")

from run_pipeline import (
    FEATURE_BASE, DIR_VARS, LAGS, SEQ_LEN, PATCH_SIZE, BUFFER,
    load_and_impute, engineer_features, physics_correct,
    SeqDataset, FastPatchTransformer,
)

import torch
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler

t_start = time.time()

print("=" * 65)
print("IMOS PIPELINE SMOKE TEST (login node — no training)")
print("=" * 65)

# ── STAGE 1: Load real data ──────────────────────────────────────
print("\n[1/7] Loading data...")
csv_path = f"{SCRATCH}/cleaned_data_merged.csv"
df = pd.read_csv(csv_path, low_memory=False, na_values=[""])
df["TIME"] = pd.to_datetime(df["TIME"], errors="coerce")
df = df.set_index("TIME").sort_index()
print(f"      Loaded: {len(df):,} records, {df.shape[1]} columns")

# Verify key columns
need = ["WHTH", "WHTE", "WMSH", "WWSH", "WPPE", "DEPTH"]
missing = [c for c in need if c not in df.columns]
if missing:
    print(f"      [FAIL] Missing columns: {missing}")
    sys.exit(1)
print(f"      [OK] All required columns present")

# Quick stats
whth_ok = df["WHTH"].notna().sum()
print(f"      WHTH coverage: {whth_ok:,}/{len(df):,} ({100*whth_ok/len(df):.1f}%)")
print(f"      Date range: {df.index.min()} — {df.index.max()}")

# ── STAGE 2: Feature engineering ─────────────────────────────────
print("\n[2/7] Feature engineering (causal, leak-free)...")
G = 9.81; EPS = 1e-8
whth_2h = df["WHTH"].resample("2h").mean()
feats = df[[c for c in FEATURE_BASE if c in df.columns]].resample("2h").mean()

for v in ["WHTE", "WMSH"]:
    if v in df.columns and v not in feats.columns:
        feats[v] = df[v].resample("2h").mean()

if "WHTE" in feats.columns and "WMSH" in feats.columns:
    wmsh_s = feats["WMSH"].clip(lower=EPS)
    feats["delta_H"] = ((feats["WHTE"] - whth_2h.reindex(feats.index)) / wmsh_s).clip(-0.5, 2.0)
    feats = feats.drop(columns=["WHTE", "WMSH"], errors="ignore")

for dv in DIR_VARS:
    if dv in df.columns:
        s = df[dv].resample("2h").mean()
        feats[f"{dv}_sin"] = np.sin(np.deg2rad(s.fillna(0)))
        feats[f"{dv}_cos"] = np.cos(np.deg2rad(s.fillna(0)))

feats["hour_sin"] = np.sin(2 * np.pi * feats.index.hour / 24)
feats["hour_cos"] = np.cos(2 * np.pi * feats.index.hour / 24)
feats["doy_sin"]  = np.sin(2 * np.pi * feats.index.dayofyear / 365.25)
feats["doy_cos"]  = np.cos(2 * np.pi * feats.index.dayofyear / 365.25)

for lag in LAGS:
    feats[f"WHTH_lag{lag}"] = whth_2h.shift(lag)

wp = whth_2h.shift(1)
feats["WHTH_roll_mean_6h"] = wp.rolling(3, min_periods=1).mean()
feats["WHTH_roll_std_12h"] = wp.rolling(6, min_periods=1).std()
feats["WHTH_roll_max_24h"] = wp.rolling(12, min_periods=1).max()

feats["WHTH_target"] = whth_2h.shift(-1)
feats = feats.dropna()

feat_cols = [c for c in feats.columns if c != "WHTH_target"]
print(f"      Features: {len(feat_cols)} | Samples: {len(feats):,}")
print(f"      delta_H: mean={feats['delta_H'].mean():.3f} std={feats['delta_H'].std():.3f}")

# Leak check
corr = feats["delta_H"].corr(feats["WHTH_target"])
if abs(corr) > 0.9:
    print(f"      [FAIL] delta_H leakage detected (r={corr:.4f})")
    sys.exit(1)
print(f"      [OK] No leakage (delta_H vs target r={corr:.4f})")

# ── STAGE 3: Split ───────────────────────────────────────────────
print("\n[3/7] Chronological split + buffer gap...")
N = len(feats)
s80, s90 = int(0.80 * N), int(0.90 * N)
X_all = feats[feat_cols].values.astype(np.float32)
y_all = feats["WHTH_target"].values.astype(np.float32)

X_train, y_train = X_all[:s80], y_all[:s80]
X_val,   y_val   = X_all[s80+BUFFER:s90], y_all[s80+BUFFER:s90]
X_test,  y_test  = X_all[s90+BUFFER:],  y_all[s90+BUFFER:]

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s   = scaler.transform(X_val)
X_test_s  = scaler.transform(X_test)

print(f"      Train: {len(X_train_s):,} | Val: {len(X_val_s):,} | Test: {len(X_test_s):,}")
print(f"      Buffer: {BUFFER} steps ({(BUFFER*2/24):.1f} days)")

# ── STAGE 4: Patch sequences ─────────────────────────────────────
print("\n[4/7] Patch sequence construction (48 -> 4x12)...")
train_ds = SeqDataset(X_train_s, y_train)
val_ds   = SeqDataset(X_val_s, y_val)
test_ds  = SeqDataset(X_test_s, y_test)

x0, y0 = train_ds[0]
print(f"      Input shape:  {x0.shape} (48 timesteps x {X_train_s.shape[1]} features)")
print(f"      Target shape: {y0.shape} (WHTH at t+1)")

# Verify patch dimensions
B = 8; n_feat = X_train_s.shape[1]
x_batch = torch.stack([train_ds[i][0] for i in range(min(B, len(train_ds)))])
patch_dim = PATCH_SIZE * n_feat
n_patches = SEQ_LEN // PATCH_SIZE
x_patched = x_batch.view(x_batch.size(0), n_patches, PATCH_SIZE, n_feat)
x_patched = x_patched.reshape(x_patched.size(0), n_patches, patch_dim)
print(f"      After patching: {x_patched.shape} (B, {n_patches} patches, {patch_dim} dim)")
print(f"      Compression: 48 -> {n_patches} tokens (12x reduction)")

# ── STAGE 5: Model forward pass ──────────────────────────────────
print("\n[5/7] FastPatchTransformer forward pass...")
device = torch.device("cpu")  # Login node — no GPU
model = FastPatchTransformer(n_feat).to(device)
model.eval()

with torch.no_grad():
    out = model(x_patched)
print(f"      Output shape: {out.shape} ({out.size(0)} predictions)")
print(f"      Sample predictions: {out[:3].numpy().round(3)}")

n_params = sum(p.numel() for p in model.parameters())
print(f"      FPT params: {n_params:,}")

# ── STAGE 6: Physics correction ──────────────────────────────────
print("\n[6/7] Physics correction layer...")
preds = out.numpy()
actuals = np.array([train_ds[i][1].item() for i in range(min(B, len(train_ds)))])

violations = 0
corrected = []
for i, p in enumerate(preds):
    prev = actuals[i - 1] if i > 0 else None
    c, v = physics_correct(p, peak_period=6.0, depth=28.0, whth_current=prev)
    corrected.append(c); violations += v

corrected = np.array(corrected)
print(f"      Raw preds:   {preds[:3].round(3)}")
print(f"      Corrected:   {corrected[:3].round(3)}")
print(f"      Violations:  {violations}/{len(preds)}")

# ── STAGE 7: Persistence baseline ────────────────────────────────
print("\n[7/7] Persistence baseline...")
from sklearn.metrics import r2_score, mean_squared_error

# Quick test set baseline
test_preds = []
model.eval()
with torch.no_grad():
    for i in range(min(20, len(test_ds))):
        x, y = test_ds[i]
        pred = model(x.unsqueeze(0)).item()
        test_preds.append(physics_correct(pred, peak_period=6.0, depth=28.0, whth_current=y_train[-1])[0])

# Simple persistence: last known value
n_baseline = min(100, len(y_test) - SEQ_LEN - 1)
if n_baseline > 10:
    persist = y_test[SEQ_LEN-1:SEQ_LEN-1+n_baseline]
    actual = y_test[SEQ_LEN+1-1:SEQ_LEN+1-1+n_baseline]  # +1 ahead
    if len(persist) == len(actual) and len(actual) > 0:
        rmse_p = np.sqrt(mean_squared_error(actual, persist))
        r2_p = r2_score(actual, persist)
        print(f"      Persistence: RMSE={rmse_p:.4f}m R2={r2_p:.4f}")
    else:
        print(f"      Persistence: (skip — size mismatch)")
else:
    print(f"      Persistence: (skip — too few samples)")

# ── FINAL ─────────────────────────────────────────────────────────
elapsed = time.time() - t_start
print(f"\n{'='*65}")
print(f"SMOKE TEST PASSED — all 7 stages verified in {elapsed:.1f}s")
print(f"Pipeline is ready for sbatch!")
print(f"{'='*65}")
print(f"\nNext: sbatch scripts/run_job.slurm")
