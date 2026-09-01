#!/usr/bin/env python3
"""
Pipeline_libraries_test.py — LOCAL smoke test of the real pipeline on
synthetic data (CPU only, no HF/GPU). Exercises the actual train path
(train_fpt / train_gbr), checkpoint artifacts, physics correction and the
predict-mode data flow. This is the CI/local gate before Bunya.

Usage:  python Pipeline_libraries_test.py   (~2-4 min)
"""

import os, sys, time, tempfile, shutil, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from run_pipeline import (
    SEQ_LEN, BUFFER, WINDOW_MAX_STEP_H,
    load_and_impute, engineer_features, valid_window_starts, build_te_meta,
    train_fpt, train_gbr, physics_correct, _atomic_save, Logger,
    FastPatchTransformer, SeqDataset,
)

import joblib
import torch
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler

t_start = time.time()
failures = []
def check(cond, label):
    print(f"  [{'OK' if cond else 'FAIL'}] {label}")
    if not cond:
        failures.append(label)

print("=" * 65)
print("PIPELINE LIBRARIES TEST — real pipeline, synthetic 3-mooring data")
print("=" * 65)

tmpdir = tempfile.mkdtemp(prefix="plib_test_")
try:
    # ── 1. Synthetic data: 3 moorings x 800 rows @2h with small gaps ──
    print("\n[1/6] Generating synthetic 3-mooring data (small gaps included)...")
    np.random.seed(42)
    rows = []
    for lat, lon, depth, base in [(-19.30, 147.62, 28.0, 2.5),
                                  (-20.50, 148.10, 40.0, 3.2),
                                  (-18.10, 146.70, 60.0, 1.8)]:
        t = pd.date_range("2025-01-01", periods=800, freq="2h")
        tide = 1.0 + 0.8 * np.sin(2 * np.pi * np.arange(800) / (12.42 / 2))
        whth = np.maximum(0.05, base * tide + np.random.exponential(0.5, 800)
                          + np.random.normal(0, 0.15, 800))
        for i, ts in enumerate(t):
            rows.append({"TIME": ts, "WHTH": whth[i], "WHTE": whth[i] * 1.02,
                         "WMSH": whth[i] * 0.31, "WWSH": whth[i] * 0.75,
                         "SWSH": whth[i] * 0.12, "WPPE": 4.5 + whth[i] * 0.4,
                         "WWPP": 4.5 + whth[i] * 0.38, "SWPP": 4.5 + whth[i] * 0.34,
                         "WPTH": 4.0 + whth[i] * 0.3, "WPMH": 5.0 + whth[i] * 0.5,
                         "WPTE": 4.0 + whth[i] * 0.3, "WPDI": 135.0,
                         "WWPD": 135.0, "SWPD": 135.0, "DEPTH": depth,
                         "LATITUDE": lat, "LONGITUDE": lon})
    df = pd.DataFrame(rows)
    df.loc[np.random.choice(len(df), 60), "WHTH"] = np.nan  # exercises gap imputation
    csv_path = os.path.join(tmpdir, "syn.csv")
    df.to_csv(csv_path, index=False)
    check(len(df) == 2400, f"{len(df):,} synthetic rows across 3 moorings")

    # ── 2. Real load path (QC skip: no QC column; moorings; gap imputation) ──
    LOG = Logger()
    ldf, stats = load_and_impute(csv_path, LOG)
    check(stats["n_stations"] == 3, f"load_and_impute: {stats}")
    check(stats["n_imputed"] > 0, f"gap imputation filled {stats['n_imputed']} rows")

    # ── 3. Real feature engineering ──
    feats_df, feat_cols, whth_ref, blocks = engineer_features(ldf, LOG)
    check(len(blocks) == 3, f"engineer_features: {len(feats_df):,} samples, "
                            f"{len(feat_cols)} features, {len(blocks)} blocks")

    # ── 4. Split + contiguous windows ──
    N = len(feats_df); s80, s90 = int(0.8 * N), int(0.9 * N)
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
    d = feats_df.index.to_series().diff().dt.total_seconds().to_numpy(dtype=float) / 3600.0
    starts_g = np.concatenate([tr, va + (s80+BUFFER), te + (s90+BUFFER)])
    steps = np.concatenate([d[s+1:s+SEQ_LEN] for s in starts_g])
    check(len(tr) > 100 and len(va) > 0 and len(te) > 0,
          f"windows: tr={len(tr):,} va={len(va):,} te={len(te):,}")
    check(np.nanmax(steps) <= WINDOW_MAX_STEP_H,
          f"contiguity: max within-window step {np.nanmax(steps):.2f} h")

    # ── 5. Train via the REAL trainers (tiny) ──
    device = torch.device("cpu")
    te_starts_g = te + (s90+BUFFER)
    te_meta_win = build_te_meta(feats_df, whth_ref,
                                te_starts_g + SEQ_LEN - 1, te_starts_g + SEQ_LEN)
    row_pos = np.arange(s90+BUFFER, N)
    te_meta_rows = build_te_meta(feats_df, whth_ref, row_pos, row_pos)
    print("\n[5/6] train_fpt (3 epochs, real trainer)...")
    rmse_fpt, r2_fpt, _hist, ps_fpt = train_fpt(
        X_train_s, y_train, X_val_s, y_val, X_test_s, y_test, device,
        tmpdir, LOG, te_meta_win, epochs=3, batch_size=64,
        tr_starts=tr, va_starts=va, te_starts=te)
    check(np.isfinite(rmse_fpt) and len(ps_fpt) > 0,
          f"FPT RMSE={rmse_fpt:.4f} R2={r2_fpt:.4f}, per-station={len(ps_fpt)}")
    check(os.path.exists(os.path.join(tmpdir, "fpt_best.pt")), "fpt_best.pt written (atomic)")

    print("\n[6/6] train_gbr (real trainer; row-aligned meta)...")
    # NOTE: train_gbr runs a fixed 15-iteration RandomizedSearchCV — acceptable
    # on synthetic data (~30-60s CPU).
    rmse_gbr, r2_gbr, ps_gbr = train_gbr(X_train_s, y_train, X_test_s, y_test,
                                         feat_cols, tmpdir, LOG, te_meta_rows)
    check(np.isfinite(rmse_gbr) and len(ps_gbr) > 0,
          f"GBR RMSE={rmse_gbr:.4f} R2={r2_gbr:.4f}, per-station={len(ps_gbr)}")
    check(os.path.exists(os.path.join(tmpdir, "gbr_model.pkl")), "gbr_model.pkl written")

    # predict-flow sanity: load GBR + scaler, predict window rows (like run_predict)
    joblib.dump(scaler, os.path.join(tmpdir, "scaler.pkl"))
    loaded_gbr = joblib.load(os.path.join(tmpdir, "gbr_model.pkl"))
    gbr = loaded_gbr["model"] if isinstance(loaded_gbr, dict) and "model" in loaded_gbr else loaded_gbr
    X_all_s = scaler.transform(X_all)
    raw = gbr.predict(X_all_s[starts_g + SEQ_LEN - 1]).astype(float)
    c, v = physics_correct(float(raw[0]), peak_period=6.0, depth=28.0,
                           whth_current=float(whth_ref.iloc[starts_g[0] + SEQ_LEN]))
    check(c >= 0.0, f"predict-flow: raw={raw[0]:.3f} corrected={c:.3f} ({v} violations)")

finally:
    shutil.rmtree(tmpdir, ignore_errors=True)

elapsed = time.time() - t_start
print("\n" + "=" * 65)
if failures:
    print(f"PIPELINE LIBRARIES TEST FAILED ({len(failures)}): {failures}")
    sys.exit(1)
print(f"PIPELINE LIBRARIES TEST PASSED in {elapsed:.1f}s")
print("=" * 65)
