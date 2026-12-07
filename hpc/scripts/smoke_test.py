#!/usr/bin/env python3
"""
smoke_test.py — Fast end-to-end pipeline test for Bunya (login node or a
general/debug salloc). Verifies the REAL pipeline functions with real data
(no training). Runs in <60s, no GPU needed.

Usage:
  module load miniforge/26.1.0-0
  source $ROOTMINIFORGE/etc/profile.d/conda.sh
  conda activate deepseek_env
  python scripts/smoke_test.py
"""

import sys, os, time, warnings, json, tempfile, shutil
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

# ── IMPORT PIPELINE COMPONENTS ───────────────────────────────────
# M4: portable scratch root (CI/local can point at a temp dir)
SCRATCH = os.environ.get("IMOS_SCRATCH", f"/scratch/user/{os.environ.get('USER', 'unknown')}/imos_wave")
sys.path.insert(0, f"{SCRATCH}/src")

from run_pipeline import (
    SEQ_LEN, BUFFER, WINDOW_MAX_STEP_H,
    load_and_impute, engineer_features, physics_correct, valid_window_starts,
    SeqDataset, build_te_meta, _per_station_metrics, Logger,
)
sys.path.insert(0, f"{SCRATCH}/src")
from training_logger import RunRecorder
from models.patch_regressor import PatchRegressor, FakeEncoder

import joblib
import torch
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler

t_start = time.time()
LOG = Logger()
failures = []

def check(cond, label):
    print(f"      [{'OK' if cond else 'FAIL'}] {label}")
    if not cond:
        failures.append(label)

print("=" * 65)
print("IMOS PIPELINE SMOKE TEST (real pipeline functions, no training)")
print("=" * 65)

# ── STAGE 1: Load via the real loader (QC filter + moorings + imputation) ──
print("\n[1/7] load_and_impute (QC filter, mooring clustering, gap imputation)...")
csv_path = f"{SCRATCH}/cleaned_data_merged.csv"
df, stats = load_and_impute(csv_path, LOG)
check(len(df) > 0, f"loaded {len(df):,} rows")
check(stats["n_stations"] >= 1, f"{stats['n_stations']} mooring(s) detected")
print(f"      stats: {stats}")
check(df["WHTH"].notna().sum() > 1000, f"{df['WHTH'].notna().sum():,} WHTH-valid rows")
if "WHTH_quality_control" in df.columns:
    bad_qc = int(pd.to_numeric(df["WHTH_quality_control"], errors="coerce").isin([2, 3, 4]).sum())
    check(bad_qc == 0, f"no QC-bad rows survive ({bad_qc})")

# ── STAGE 2: Real feature engineering ─────────────────────────────
print("\n[2/7] engineer_features (per-mooring blocks)...")
feats_df, feat_cols, whth_ref, blocks = engineer_features(df, LOG)
check(len(feats_df) > 1000, f"{len(feats_df):,} samples, {len(feat_cols)} features")
check(len(blocks) >= 1, f"{len(blocks)} mooring block(s)")
sizes = [be - bs for bs, be, _ in blocks]
print(f"      block sizes: min={min(sizes):,} max={max(sizes):,}")

# ── STAGE 3: Split + scaler + windows (same as main) ──────────────
print("\n[3/7] Split, scaler, time-contiguous windows...")
N = len(feats_df); s80, s90 = int(0.80 * N), int(0.90 * N)
X_all = feats_df[feat_cols].values.astype(np.float32)
y_all = feats_df["WHTH_target"].values.astype(np.float32)
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_all[:s80])
X_val_s   = scaler.transform(X_all[s80+BUFFER:s90])
X_test_s  = scaler.transform(X_all[s90+BUFFER:])
tr = valid_window_starts(blocks, 0, s80, feats_df.index)
va = valid_window_starts(blocks, s80+BUFFER, s90, feats_df.index) - (s80+BUFFER)
te = valid_window_starts(blocks, s90+BUFFER, N, feats_df.index) - (s90+BUFFER)
check(len(tr) > 100 and len(va) > 0 and len(te) > 0,
      f"windows: train={len(tr):,} val={len(va):,} test={len(te):,}")

# ── STAGE 4: Window contiguity regression (audit N2) ──────────────
print("\n[4/7] Window contiguity regression check...")
d = feats_df.index.to_series().diff().dt.total_seconds().to_numpy(dtype=float) / 3600.0
starts_g = np.concatenate([tr, va + (s80+BUFFER), te + (s90+BUFFER)])
steps = np.concatenate([d[s+1:s+SEQ_LEN] for s in starts_g]) if len(starts_g) else np.array([])
check(len(steps) > 0 and np.nanmax(steps) <= WINDOW_MAX_STEP_H,
      f"max within-window step {np.nanmax(steps):.2f} h <= {WINDOW_MAX_STEP_H} h "
      f"({len(steps):,} steps)")

# ── STAGE 5: PatchRegressor forward + RunRecorder roundtrip ───────
print("\n[5/7] PatchRegressor forward + RunRecorder roundtrip (real windows, CPU)...")
device = torch.device("cpu")
n_feat = len(feat_cols)
encoder = FakeEncoder(hidden=64)
model = PatchRegressor(encoder, n_feat, hidden=64).to(device)
model.eval()
te_ds = SeqDataset(X_test_s, y_all[s90+BUFFER:], valid=te)
x0, y0 = te_ds[0]
check(x0.shape == (SEQ_LEN, n_feat), f"window shape {tuple(x0.shape)}")
with torch.no_grad():
    out = model(x0.unsqueeze(0).to(device))
check(out.shape == (1,), f"PatchRegressor output shape {tuple(out.shape)}")

# RunRecorder roundtrip: all persistence sinks exercised on a temp run dir
# shaped like production (outputs/runs/{model}/{hp}) so the shared
# index.jsonl sink is exercised too
tmp_root = tempfile.mkdtemp(prefix="recorder_roundtrip_")
tmp_run = os.path.join(tmp_root, "runs", "patch", "hp0")
try:
    rec = RunRecorder(tmp_run, "smoke_roundtrip", LOG, checkpoint_keep=2)
    cfg = {"model_key": "patch", "hp_key": "hp0", "model_id": "fake/fake",
           "priority": 0, "lr": 1e-4, "batch_size": 8, "epochs_max": 2,
           "epochs_min": 1, "weight_decay": 1e-3, "split": [0.8, 0.1, 0.1],
           "buffer": 48, "seq_len": 48, "patch_size": 12, "seed": 42,
           "hidden": 64, "n_feat": n_feat, "family": "patch"}
    rec.start(cfg)
    rec.update({"n_trainable": 42, "n_total": 4242, "node": "smoke", "gpu_id": -1})
    rec.log_step(0, 0, {"loss": 0.5, "grad_norm": 0.1, "lr": 1e-4})
    rec.log_epoch(0, {"train_loss": 0.5, "val_loss": 0.4, "epoch_duration_s": 1.0,
                      "is_best": True, "lr": 1e-4})
    rec.save_predictions("val", 0, ["t1", "t2"], ["m1", "m2"],
                         [0.5, 0.6], [0.5, 0.6], [0.55, 0.65], [0, 0])
    rec.save_checkpoint(0, {"epoch": 0, "model": {"proj.weight": torch.zeros(4, 4)},
                            "optimizer": {}, "scheduler": {}, "best_val": 0.4},
                        is_best=True)
    rec.save_predictions("test", -1, ["t3"], ["m1"], [0.7], [0.7], [0.72], [0])
    rec.finish({"rmse": 0.1, "r2": 0.9, "per_station": {}, "val_rmse_best": 0.4})
    for fname in ("run.json", "epochs.jsonl", "steps.jsonl", "system.jsonl",
                  "errors.log", "results.json", "test_predictions.csv",
                  "checkpoints/epoch_0.pt", "checkpoints/best.pt"):
        check(os.path.exists(os.path.join(tmp_run, fname)),
              f"recorder artifact {fname}")
    with open(os.path.join(tmp_run, "epochs.jsonl")) as f:
        check(len(f.readlines()) >= 1, "epochs.jsonl has >=1 line")
    with open(os.path.join(tmp_run, "run.json")) as f:
        check(json.load(f)["status"] == "completed", "run.json status=completed")
    with open(os.path.join(tmp_root, "runs", "index.jsonl")) as f:
        check(len(f.readlines()) >= 1, "shared index.jsonl has >=1 row")
finally:
    shutil.rmtree(tmp_root, ignore_errors=True)

# ── STAGE 6: Physics correction + per-station metrics ─────────────
print("\n[6/7] Physics correction + per-station metrics...")
c, v = physics_correct(1.5, peak_period=6.0, depth=28.0, whth_current=1.0)
check(isinstance(c, float) and v >= 0, f"physics_correct(1.5, T=6s, d=28m) -> {c:.2f} m ({v} violations)")
te_starts_g = te + (s90+BUFFER)
meta = build_te_meta(feats_df, whth_ref, te_starts_g + SEQ_LEN - 1, te_starts_g + SEQ_LEN)
acts = y_all[te_starts_g + SEQ_LEN][:200]
ps = _per_station_metrics(meta["station"][:200], acts, acts * 1.01)
check(len(ps) >= 1, f"per-station metrics for {len(ps)} mooring(s)")

# ── STAGE 7: Artifact roundtrip (predict-mode contract) ───────────
print("\n[7/7] Artifact roundtrip (scaler.pkl + feature_cols.json)...")
tmpdir = tempfile.mkdtemp(prefix="smoke_artifacts_")
try:
    joblib.dump(scaler, os.path.join(tmpdir, "scaler.pkl"))
    with open(os.path.join(tmpdir, "feature_cols.json"), "w") as f:
        json.dump(feat_cols, f)
    s2 = joblib.load(os.path.join(tmpdir, "scaler.pkl"))
    with open(os.path.join(tmpdir, "feature_cols.json")) as f:
        cols2 = json.load(f)
    check(cols2 == feat_cols, "feature_cols.json roundtrip matches")
    check(s2.n_features_in_ == n_feat, f"scaler roundtrip ({s2.n_features_in_} features)")
finally:
    shutil.rmtree(tmpdir, ignore_errors=True)

elapsed = time.time() - t_start
print("\n" + "=" * 65)
if failures:
    print(f"SMOKE TEST FAILED ({len(failures)}): {failures}")
    sys.exit(1)
print(f"SMOKE TEST PASSED — all 7 stages verified in {elapsed:.1f}s")
print(f"Pipeline is ready for sbatch!")
print("=" * 65)
