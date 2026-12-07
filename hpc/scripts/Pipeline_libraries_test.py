#!/usr/bin/env python3
"""
Pipeline_libraries_test.py — LOCAL smoke test of the real pipeline on
synthetic data (CPU only, no HF/GPU). Exercises the actual training path
(TrainSession + PatchRegressor), RunRecorder persistence, checkpoint
artifacts, physics correction and the experiment matrix parse. This is the
CI/local gate before Bunya.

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
    physics_correct, _atomic_save, Logger,
    SeqDataset,
)
from training_logger import RunRecorder, TrainSession
from models.patch_regressor import PatchRegressor, FakeEncoder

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

    # ── 5. Real training loop: TrainSession + PatchRegressor (1 epoch, CPU) ──
    device = torch.device("cpu")
    te_starts_g = te + (s90+BUFFER)
    te_meta_win = build_te_meta(feats_df, whth_ref,
                                te_starts_g + SEQ_LEN - 1, te_starts_g + SEQ_LEN)
    print("\n[5/6] TrainSession + PatchRegressor (1 epoch, real loop, CPU)...")
    n_feat = X_train_s.shape[1]
    model = PatchRegressor(FakeEncoder(hidden=64), n_feat, hidden=64).to(device)
    train_ds = SeqDataset(X_train_s, y_train, valid=tr)
    val_ds = SeqDataset(X_val_s, y_val, valid=va)
    train_ldr = DataLoader(train_ds, 64, shuffle=True, drop_last=True)
    val_ldr = DataLoader(val_ds, 64, shuffle=False)
    optim = torch.optim.AdamW(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=2)
    crit = torch.nn.MSELoss()

    run_dir = os.path.join(tmpdir, "runs", "patch", "hp0")
    rec = RunRecorder(run_dir, "patch_hp0", LOG, checkpoint_keep=2)
    rec.start({"model_key": "patch", "hp_key": "hp0", "model_id": "fake/fake",
               "priority": 0, "lr": 1e-3, "batch_size": 64, "epochs_max": 2,
               "epochs_min": 1, "weight_decay": 1e-4, "split": [0.8, 0.1, 0.1],
               "buffer": 48, "seq_len": 48, "patch_size": 12, "seed": 42,
               "hidden": 64, "n_feat": n_feat, "family": "patch"})
    session = TrainSession(rec, LOG, device, deadline_fn=lambda: False)
    session.set_val_meta(["t"] * len(val_ds), ["m"] * len(val_ds), n_feat)
    session.run(model, train_ldr, val_ldr, optim, sched, crit,
                epochs_max=2, epochs_min=1, patience=4, grad_clip=1.0,
                step_log_every=50, model_name="patch_hp0")
    check(os.path.exists(os.path.join(run_dir, "epochs.jsonl")),
          "epochs.jsonl written by the real loop")
    check(os.path.exists(os.path.join(run_dir, "checkpoints", "epoch_0.pt")),
          "epoch checkpoint written (atomic)")
    with open(os.path.join(run_dir, "epochs.jsonl")) as f:
        check(len(f.readlines()) >= 1, ">=1 epoch recorded")
    rec.finish({"rmse": 0.1, "r2": 0.5, "per_station": {}})

    print("\n[6/6] Experiment matrix parse + trainer import probes...")
    import yaml
    cfg = yaml.safe_load(open(os.path.join(HERE, "..", "..", "config", "experiments.yaml")))
    runs = cfg["runs"]
    models = {}
    for r in runs:
        models.setdefault(r["model_key"], []).append(r)
    check(len(runs) == 18 and len(models) == 6 and all(len(v) >= 3 for v in models.values()),
          f"matrix: {len(runs)} runs, {len(models)} models, >=3 hp each")
    from models import MODEL_REGISTRY
    check(sorted(MODEL_REGISTRY) == ["chronos", "decoder_llm", "moirai", "timesfm"],
          f"registry families: {sorted(MODEL_REGISTRY)}")
    for fam in ("timesfm", "chronos", "moirai"):
        try:
            from models import get_trainer
            get_trainer(fam)
            print(f"  [OK] trainer importable: {fam}")
        except ImportError as e:
            print(f"  [WARN] trainer '{fam}' needs extra deps (uni2ts/timesfm): {e}")

    # predict-flow sanity: physics correction on a raw scalar (shared layer)
    c, v = physics_correct(float(2.5), peak_period=6.0, depth=28.0,
                           whth_current=float(whth_ref.iloc[starts_g[0] + SEQ_LEN]))
    check(c >= 0.0, f"physics layer: raw=2.5 corrected={c:.3f} ({v} violations)")

finally:
    shutil.rmtree(tmpdir, ignore_errors=True)

elapsed = time.time() - t_start
print("\n" + "=" * 65)
if failures:
    print(f"PIPELINE LIBRARIES TEST FAILED ({len(failures)}): {failures}")
    sys.exit(1)
print(f"PIPELINE LIBRARIES TEST PASSED in {elapsed:.1f}s")
print("=" * 65)
