#!/usr/bin/env python3
"""
data_access.py — data loaders, the experiment runner, and the auto-discovery
detectors for the reporting system. All loaders are cached per-process and
fail loudly with actionable messages.
"""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
PIPELINE = REPO / "hpc" / "src" / "run_pipeline.py"
sys.path.insert(0, str(REPO / "hpc" / "src"))

_cache = {}


def load_raw(cfg, refresh=False):
    """Raw dataset (TIME-indexed) with QC columns coerced numeric."""
    if "raw" in _cache and not refresh:
        return _cache["raw"]
    path = Path(cfg.data_csv)
    if not path.exists():
        raise FileNotFoundError(f"dataset not found: {path} (set data.csv in the config)")
    df = pd.read_csv(path, low_memory=False, na_values=[""])
    df["TIME"] = pd.to_datetime(df["TIME"], errors="coerce")
    df = df.set_index("TIME").sort_index()
    df = df[df.index.notna()]   # rows without a parseable timestamp break year/month groupbys
    for c in df.columns:
        if c.endswith("_quality_control"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    _cache["raw"] = df
    return df


def load_pipeline_view(cfg, refresh=False):
    """The pipeline's view: load_and_impute + engineer_features (34/35 features)."""
    if "feats" in _cache and not refresh:
        return _cache["feats"]
    from run_pipeline import Logger, load_and_impute, engineer_features
    df, stats = load_and_impute(str(Path(cfg.data_csv)), Logger())
    feats_df, feat_cols, whth_ref, blocks = engineer_features(df, Logger())
    _cache["feats"] = (df, stats, feats_df, feat_cols, whth_ref, blocks)
    return _cache["feats"]


def load_results(cfg):
    """results.json from the experiment dir; {} if missing."""
    path = Path(cfg.results_dir) / "results.json"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_predictions(cfg, model):
    """Test-set predictions for a model, or None."""
    fname = cfg.raw.get("data", {}).get("model_prediction_files", {}).get(model)
    if not fname:
        fname = {"fpt": "predictions_FastPatchTransformer.csv",
                 "gbr": "predictions_GradientBoosting.csv",
                 "llama": "predictions_Llama-3.1-8B+LoRA.csv"}.get(model)
    path = Path(cfg.results_dir) / fname
    if not path.exists():
        return None
    df = pd.read_csv(path, low_memory=False)
    df["TIME"] = pd.to_datetime(df["TIME"], errors="coerce")
    return df


def load_history(cfg):
    """FPT per-epoch history from results.json (train/val loss, lr)."""
    r = load_results(cfg)
    h = r.get("fpt_history") or {}
    return {k: v for k, v in h.items() if isinstance(v, list) and len(v) > 0}


def _synthetic_csv(path, n_stations=3, rows=730, seed=42):
    np.random.seed(seed)
    out = []
    for lat, lon, depth, base in [(-19.30, 147.62, 28.0, 2.5),
                                  (-20.50, 148.10, 40.0, 3.2),
                                  (-18.10, 146.70, 60.0, 1.8)][:n_stations]:
        t = pd.date_range("2025-01-01", periods=rows, freq="2h")
        tide = 1.0 + 0.8 * np.sin(2 * np.pi * np.arange(rows) / (12.42 / 2))
        whth = np.maximum(0.05, base * tide + np.random.exponential(0.5, rows)
                          + np.random.normal(0, 0.15, rows))
        for i, ts in enumerate(t):
            out.append({"TIME": ts, "WHTH": whth[i], "WHTE": whth[i] * 1.02,
                        "WMSH": whth[i] * 0.31, "WWSH": whth[i] * 0.75,
                        "SWSH": whth[i] * 0.12, "WPPE": 4.5 + whth[i] * 0.4,
                        "WWPP": 4.5 + whth[i] * 0.38, "SWPP": 4.5 + whth[i] * 0.34,
                        "WPTH": 4.0 + whth[i] * 0.3, "WPMH": 5.0 + whth[i] * 0.5,
                        "WPTE": 4.0 + whth[i] * 0.3, "WPDI": 135.0,
                        "WWPD": 135.0, "SWPD": 135.0, "DEPTH": depth,
                        "LATITUDE": lat, "LONGITUDE": lon})
    df = pd.DataFrame(out)
    df.loc[np.random.choice(len(df), int(0.03 * len(df))), "WHTH"] = np.nan
    df.to_csv(path, index=False)
    return path


def run_experiment(cfg, quick=False, profile=False, timeout=7200):
    """Run the pipeline experiment feeding the report (skips when fresh)."""
    results_dir = Path(cfg.results_dir)
    results_json = results_dir / "results.json"
    if results_json.exists() and not quick:
        print(f"REPORT: experiment exists at {results_dir} (skip training; "
              f"use --force-experiment to retrain)")
        return results_json

    models = "gbr,fpt" if not quick else "gbr"
    epochs = 3 if quick else int(cfg.raw.get("experiment", {}).get("epochs", 30))
    cmd = [sys.executable, str(PIPELINE),
           "--output", str(results_dir),
           "--model", models,
           "--epochs", str(epochs)]

    if quick:
        tmp = Path(tempfile.mkdtemp(prefix="report_quick_"))
        csv = _synthetic_csv(tmp / "syn.csv")
        cmd += ["--input", str(csv)]
    else:
        cmd += ["--input", str(Path(cfg.data_csv))]

    print("REPORT: running experiment:", " ".join(cmd[-8:]))
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    elapsed = time.time() - t0
    log_path = results_dir / "experiment_stdout.log"
    log_path.write_text(proc.stdout + "\n" + proc.stderr, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"experiment failed (exit {proc.returncode}) — see {log_path}")
    print(f"REPORT: experiment done in {elapsed/60:.1f} min -> {results_json}")
    return results_json


def auto_discovery(cfg):
    """Property detectors -> verdicts. Auto-enables plot groups downstream."""
    raw = load_raw(cfg)
    v = {}
    v["temporal"] = isinstance(raw.index, pd.DatetimeIndex)
    v["spatial"] = "LATITUDE" in raw.columns and "LONGITUDE" in raw.columns
    v["n_rows"] = int(len(raw))
    v["n_features_raw"] = int(raw.shape[1])
    v["n_moorings"] = int(raw[["LATITUDE", "LONGITUDE"]].round(3)
                          .drop_duplicates().shape[0]) if v["spatial"] else 0
    v["whth_missing_pct"] = round(100 * raw["WHTH"].isna().mean(), 1) \
        if "WHTH" in raw.columns else None
    v["high_d"] = False  # filled after pipeline view when cheap

    # outlier rate (IQR) on WHTH
    if "WHTH" in raw.columns:
        s = raw["WHTH"].dropna()
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        v["outlier_rate_pct"] = round(100 * ((s < q1 - 1.5 * (q3 - q1)) |
                                             (s > q3 + 1.5 * (q3 - q1))).mean(), 2)

    # stationarity (ADF on the flagship mooring's daily mean)
    try:
        from statsmodels.tsa.stattools import adfuller
        if "WHTH" in raw.columns:
            daily = raw["WHTH"].resample("1D").mean().dropna()
            if len(daily) > 100:
                v["adf_pvalue"] = float(adfuller(daily, maxlag=20)[1])
    except Exception:
        v["adf_pvalue"] = None

    # multicollinearity (VIF on the pipeline feature frame, top offenders)
    try:
        _df, _s, feats_df, feat_cols, _w, _b = load_pipeline_view(cfg)
        v["high_d"] = len(feat_cols) > 20
        v["n_features_model"] = len(feat_cols)
        X = feats_df[feat_cols].sample(min(5000, len(feats_df)), random_state=0)
        from statsmodels.stats.outliers_influence import variance_inflation_factor
        vif = {}
        for c in feat_cols:
            try:
                x = float(variance_inflation_factor(X.to_numpy(), feat_cols.index(c)))
                vif[c] = x if x < 1e6 else np.inf   # exact collinearity (synthetic)
            except Exception:
                vif[c] = np.nan
        v["vif_gt10"] = {c: round(x, 1) for c, x in vif.items()
                         if np.isfinite(x) and x > 10}
    except Exception as e:
        v["vif_error"] = str(e)[:120]

    print("REPORT: auto-discovery:", json.dumps(v, default=str)[:400])
    return v
