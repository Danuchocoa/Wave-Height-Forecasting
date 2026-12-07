#!/usr/bin/env python3
"""
run_pipeline.py — WHTH data pipeline for Bunya HPC (data prep + baselines)

This module now contains ONLY the model-agnostic data pipeline and shared
utilities. All model training lives in `src/models/` and is orchestrated by
`src/run_experiments.py` (the multi-model fine-tuning matrix in
`config/experiments.yaml`). GBR, FPT and the single-Llama trainer were removed.

Usage (data prep + persistence baseline, one-shot):
  python run_pipeline.py --input /scratch/user/$USER/imos_wave/cleaned_data_merged.csv \
                         --output /scratch/user/$USER/imos_wave/outputs

The driver (run_experiments.py) reuses load_and_impute / engineer_features /
valid_window_starts / build_te_meta / SeqDataset / physics_correct verbatim
and caches the prepared tensors in outputs/runs/_shared/.

Requirements:
  - Conda env 'deepseek_env' with PyTorch CUDA 12.4
  - GPU via SLURM --gres=gpu:a100:1 (see scripts/run_job.slurm)
"""

import argparse, os, sys, time, json, math, gc, hashlib, warnings
from datetime import datetime

import joblib

# =============================================================================
# PRE-FLIGHT CHECK — fail fast if any dependency is missing
# =============================================================================
def preflight_check():
    """Verify all required packages before starting the pipeline."""
    required = {
        # Core scientific
        "numpy":       "numpy",
        "pandas":      "pandas",
        "scipy":       "scipy",
        "matplotlib":  "matplotlib",
        "seaborn":     "seaborn",
        # ML
        "sklearn":     "scikit-learn",
        "statsmodels": "statsmodels",
        # DL
        "torch":       "pytorch",
        # HF ecosystem (optional: only needed by models/decoder_llm.py etc.)
        "transformers": "transformers",
        "peft":         "peft",
        "bitsandbytes": "bitsandbytes",
        "accelerate":   "accelerate",
    }

    missing = []
    hf_missing = []

    for imp_name, pkg_name in required.items():
        try:
            __import__(imp_name)
        except ImportError:
            if imp_name in ("transformers", "peft", "bitsandbytes", "accelerate"):
                hf_missing.append(pkg_name)
            else:
                missing.append(pkg_name)

    if missing:
        print(f"FATAL: Missing required packages: {missing}")
        print(f"Install: pip install {' '.join(missing)}")
        return False

    if hf_missing:
        print(f"WARNING: HF packages missing (foundation-model training will be skipped): {hf_missing}")
        print(f"Install: pip install {' '.join(hf_missing)}")

    print(f"PRE-FLIGHT OK: Python {sys.version.split()[0]}, "
          f"PyTorch {__import__('torch').__version__}, "
          f"CUDA {'YES' if __import__('torch').cuda.is_available() else 'NO'}")
    return True

if not preflight_check():
    sys.exit(1)

# Now safe to import everything
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from numpy.lib.stride_tricks import sliding_window_view

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error

warnings.filterwarnings("ignore")

# =============================================================================
# LOGGING UTILITY
# =============================================================================

class Logger:
    def __init__(self, log_path=None):
        self.start_time = time.time()
        self.log_path = log_path
        # O5: single file handle for the session (was open/close per line)
        self._fh = open(log_path, "a") if log_path else None
        self._log(f"SESSION START {datetime.now().isoformat()}")
    def _log(self, msg):
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{stamp}] {msg}"
        print(line, flush=True)
        if self._fh:
            self._fh.write(line + "\n")
            self._fh.flush()
    def warn(self, msg):
        self._log(f"WARNING: {msg}")
    def error(self, msg):
        self._log(f"ERROR: {msg}")
    def close(self):
        if self._fh:
            self._fh.close()
            self._fh = None
    def elapsed(self):
        e = time.time() - self.start_time
        h, m = divmod(e, 3600); m, s = divmod(m, 60)
        return f"{int(h)}h{int(m)}m{int(s)}s"
    def step(self, desc, dt):
        self._log(f"DONE {desc} in {dt:.1f}s [{self.elapsed()}]")

def clear_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

def _atomic_save(obj, path):
    """Write to a temp file then atomically rename — a walltime kill mid-write
    can never leave a corrupt checkpoint at `path`."""
    tmp = f"{path}.tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)

# =============================================================================
# CONFIGURATION
# =============================================================================
G = 9.81; EPS = 1e-8
SEQ_LEN = 48; PATCH_SIZE = 12; STEPS_AHEAD = 1; BUFFER = 48

FEATURE_BASE = ["WWSH","SWSH","WPPE","WWPP","SWPP","WPTH","WPMH","WPTE","DEPTH"]
DIR_VARS     = ["WPDI", "WWPD", "SWPD"]
LAGS         = [1, 2, 3, 6, 12, 24]

# Mooring identity clustering is shared with the export adapter (M2):
# hpc/src/moorings.py — assign_moorings, MOORING_TOL_DEG, MOORING_PREC,
# NO_COORD_STATION.
from moorings import MOORING_TOL_DEG, MOORING_PREC, NO_COORD_STATION, assign_moorings

# Gap-aware imputation defaults (empty 2h bins between data, capped length)
IMPUTE_MAX_GAP_BINS = 12   # 24 h
WINDOW_MAX_STEP_H   = 3.0  # contiguity tolerance for 2h-cadence windows
SEED                = 42

# D5: feature-columns fingerprint embedded in checkpoints and validated on
# load — set by the driver before training
CURRENT_FEATURE_COLS_SHA = ""


def _feature_cols_sha(feat_cols):
    return hashlib.sha256(json.dumps(list(feat_cols)).encode()).hexdigest()[:12]

# =============================================================================
# DATA LOADING
# =============================================================================


def _monthly_ref_stats(sub, g_mean, g_std):
    """Station's own 2011-2014 monthly WHTH stats; fall back to all-years,
    then global. Returns (monthly_mean, monthly_std) or (None, None)."""
    ref = sub[sub.index.year.isin([2011, 2012, 2013, 2014])]["WHTH"].dropna()
    if len(ref) == 0:
        ref = sub["WHTH"].dropna()
    by_month = ref.groupby(ref.index.month)
    if len(by_month) >= 2:
        return by_month.mean(), by_month.std().fillna(0.1)
    if g_mean is not None:
        return g_mean, g_std
    return None, None

def _synthetic_row(ts, whth, lat, lon, depth, dir_med):
    """All FEATURE_BASE/delta_H/direction columns so the row survives FE."""
    wppe = 4.5 + whth * 0.4
    wpth = 4.0 + whth * 0.3
    return {"TIME": ts, "WHTH": whth, "WWSH": whth * 0.75, "SWSH": whth * 0.12,
            "WPPE": wppe, "WPTH": wpth, "WPMH": whth * 1.4, "WPTE": wpth,
            "WHTE": whth * 1.05, "WMSH": whth * 0.31,
            "WWPP": wppe, "SWPP": wppe * 0.95,
            "WPDI": dir_med[0], "WWPD": dir_med[1], "SWPD": dir_med[2],
            "LATITUDE": lat, "LONGITUDE": lon, "DEPTH": depth,
            "_is_imputed": True}

def load_and_impute(data_path, log, station_filter=None, no_impute=False,
                    impute_max_gap=IMPUTE_MAX_GAP_BINS, no_qc_filter=False):
    t0 = time.time()
    log._log(f"Loading: {data_path}")
    df = pd.read_csv(data_path, low_memory=False, na_values=[""])
    df["TIME"] = pd.to_datetime(df["TIME"], errors="coerce")
    df = df.set_index("TIME").sort_index()
    log._log(f"Loaded: {len(df):,} records, {df.shape[1]} cols")

    # D6: coerce wave columns to numeric — a CSV with object-dtype wave vars
    # (e.g. mixed string dtypes after a manual edit) would otherwise crash
    # inside resample() with an opaque error
    wave_cols = [c for c in list(FEATURE_BASE) + DIR_VARS + ["WHTH", "WHTE", "WMSH"]
                 if c in df.columns and df[c].dtype == object]
    if wave_cols:
        for c in wave_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        log._log(f"Dtype coercion: fixed {len(wave_cols)} object-dtype wave columns: {wave_cols}")

    n_qc_dropped = 0
    if "WHTH_quality_control" in df.columns and not no_qc_filter:
        qc = pd.to_numeric(df["WHTH_quality_control"], errors="coerce")
        bad = qc.isin([2, 3, 4])
        if bad.any():
            n_qc_dropped = int(bad.sum())
            df = df[~bad]
            log._log(f"QC filter: dropped {n_qc_dropped:,} rows with WHTH_quality_control in {{2,3,4}}")

    # Mooring identity (clustered coordinates; DEPTH stays a feature)
    df, mooring_map = assign_moorings(df, log)

    # N5: drop duplicate (TIME, mooring) rows — keep the best-QC row (coordinate
    # rounding can collapse distinct deployments into one bin)
    n_dup = int(df.reset_index().duplicated(subset=["TIME", "station_key"]).sum())
    if n_dup:
        df = df.reset_index()
        if "WHTH_quality_control" in df.columns:
            qc = pd.to_numeric(df["WHTH_quality_control"], errors="coerce")
            # stable argsort puts good QC (0) first and NaNs last
            df = df.iloc[qc.to_numpy().argsort(kind="stable")]
        df = df.drop_duplicates(subset=["TIME", "station_key"], keep="first")
        df = df.set_index("TIME").sort_index()
        log._log(f"Dedup: dropped {n_dup:,} duplicate (TIME, mooring) rows (kept best QC)")

    stations = df.groupby("station_key", sort=False)
    log._log(f"Moorings detected: {stations.ngroups}")

    # Optional single-mooring filter (reproduces the original single-station regime)
    if station_filter is not None:
        parts = [float(p) for p in station_filter.split()]
        if len(parts) not in (2, 3):
            log._log("FATAL: --station expects 'LAT LON [DEPTH]'")
            sys.exit(1)
        if len(parts) == 3:
            log._log("NOTE: DEPTH in --station is ignored (mooring identity is coordinate-based)")
        target = mooring_map.get((round(parts[0], MOORING_PREC), round(parts[1], MOORING_PREC)))
        if target is None:
            log._log("FATAL: --station point not near any mooring. Available moorings:")
            for key, sub in stations:
                if key != NO_COORD_STATION:
                    log._log(f"  {sub['station_label'].iloc[0]:28s} {len(sub):,} rows")
            sys.exit(1)
        df = df[df["station_key"] == target[0]]
        if len(df) == 0:
            log._log(f"FATAL: --station matched mooring {target[1]} but it has no rows")
            sys.exit(1)
        log._log(f"Mooring filter applied: {target[1]} ({len(df):,} rows)")

    # Gap-aware imputation: fill SHORT empty 2h bins between data (sensor
    # outages), never whole years. Long gaps (deployments) are left alone.
    n_imputed = 0
    if "_is_imputed" not in df.columns:
        df["_is_imputed"] = False
    if not no_impute and "WHTH" in df.columns:
        ref_global = df[df.index.year.isin([2011, 2012, 2013, 2014])]["WHTH"].dropna()
        if len(ref_global) > 0:
            g_monthly_mean = ref_global.groupby(ref_global.index.month).mean()
            g_monthly_std  = ref_global.groupby(ref_global.index.month).std().fillna(0.1)
        else:
            g_monthly_mean, g_monthly_std = None, None

        np.random.seed(42)
        imputed_rows = []
        for key, sub in df.groupby("station_key", sort=False):
            if key == NO_COORD_STATION or "WHTH" not in sub.columns:
                continue
            whth_2h = sub["WHTH"].resample("2h").mean()
            na = whth_2h.isna().to_numpy()
            if not na.any():
                continue
            edges = np.where(np.diff(np.concatenate(([0], na.view(np.int8), [0]))))[0]
            runs = list(zip(edges[0::2], edges[1::2]))  # (start, end_excl) empty-bin runs
            interior = [(rs, re_) for rs, re_ in runs
                        if 0 < rs and re_ < len(whth_2h) and (re_ - rs) <= impute_max_gap]
            if not interior:
                continue
            monthly_mean, monthly_std = _monthly_ref_stats(sub, g_monthly_mean, g_monthly_std)
            if monthly_mean is None:
                continue
            lat = sub["LATITUDE"].median()
            lon = sub["LONGITUDE"].median()
            depth = sub["DEPTH"].median()
            dir_med = tuple(float(sub[c].median()) if pd.notna(sub[c].median()) else 135.0
                            for c in ("WPDI", "WWPD", "SWPD"))
            label = sub["station_label"].iloc[0]
            for rs, re_ in interior:
                for ts in whth_2h.index[rs:re_]:
                    mu = monthly_mean.get(ts.month, 1.0)
                    sig = monthly_std.get(ts.month, 0.3)
                    whth = max(0.03, np.random.normal(mu, sig * 0.6))
                    row = _synthetic_row(ts, whth, lat, lon, depth, dir_med)
                    row["station_key"] = key
                    row["station_label"] = label
                    imputed_rows.append(row)
            log._log(f"Imputed {sum(re_-rs for rs, re_ in interior)} bins for {label}")

        if imputed_rows:
            df_imp = pd.DataFrame(imputed_rows).set_index("TIME")
            for c in df.columns:
                if c not in df_imp.columns:
                    df_imp[c] = np.nan
            df = pd.concat([df, df_imp[df.columns]]).sort_index()
            n_imputed = len(df_imp)
            log._log(f"Imputed {n_imputed:,} short-gap rows (max gap {impute_max_gap} bins)")
    else:
        log._log("Imputation skipped" if no_impute else "No WHTH column — imputation skipped")

    log.step("Data loading", time.time() - t0)
    return df, {"n_imputed": n_imputed, "n_qc_dropped": n_qc_dropped,
                "n_stations": int(df["station_key"].nunique())}

# =============================================================================
# FEATURE ENGINEERING
# =============================================================================

def _engineer_station_block(sub, log):
    """Feature engineering for ONE station's rows (multi-station-aware).

    Lags, rolling stats and the target are computed per station block so they
    never cross station boundaries. Math is identical to the original
    single-station implementation.
    """
    sub = sub.sort_index()
    whth_2h = sub["WHTH"].resample("2h").mean()
    feats = sub[[c for c in FEATURE_BASE if c in sub.columns]].resample("2h").mean()
    # N9: per-bin sample count lets the model see the sampling regime
    # (10-min bursts vs 1-h vs 2-h cadence averaged into the same bin)
    feats["n_samples_in_bin"] = sub["WHTH"].resample("2h").count()

    # delta_H
    for v in ["WHTE", "WMSH"]:
        if v in sub.columns and v not in feats.columns:
            feats[v] = sub[v].resample("2h").mean()
    if "WHTE" in feats.columns and "WMSH" in feats.columns:
        wmsh_s = feats["WMSH"].clip(lower=EPS)
        feats["delta_H"] = ((feats["WHTE"] - whth_2h.reindex(feats.index)) / wmsh_s).clip(-0.5, 2.0)
        feats = feats.drop(columns=["WHTE", "WMSH"], errors="ignore")
    else:
        feats["delta_H"] = 0.3077

    # Direction sin/cos + presence flag (N6: fillna(0) would encode missing
    # directions as north — the presence flag lets the model distinguish)
    for dv in DIR_VARS:
        if dv in sub.columns:
            s = sub[dv].resample("2h").mean()
            feats[f"{dv}_sin"] = np.sin(np.deg2rad(s.fillna(0)))
            feats[f"{dv}_cos"] = np.cos(np.deg2rad(s.fillna(0)))
            feats[f"{dv}_present"] = s.notna().astype(np.float32)

    # Temporal
    feats["hour_sin"] = np.sin(2 * np.pi * feats.index.hour / 24)
    feats["hour_cos"] = np.cos(2 * np.pi * feats.index.hour / 24)
    feats["doy_sin"]  = np.sin(2 * np.pi * feats.index.dayofyear / 365.25)
    feats["doy_cos"]  = np.cos(2 * np.pi * feats.index.dayofyear / 365.25)

    # Lagged WHTH
    for lag in LAGS:
        feats[f"WHTH_lag{lag}"] = whth_2h.shift(lag)

    # Rolling (causal: shift before roll)
    wp = whth_2h.shift(1)
    feats["WHTH_roll_mean_6h"] = wp.rolling(3, min_periods=1).mean()
    feats["WHTH_roll_std_12h"] = wp.rolling(6, min_periods=1).std()
    feats["WHTH_roll_max_24h"] = wp.rolling(12, min_periods=1).max()

    # Target
    feats["WHTH_target"] = whth_2h.shift(-1)
    return feats, whth_2h

def engineer_features(df, log):
    """Per-station feature engineering.

    Returns (feats_df, feat_cols, whth_ref, blocks):
      feats_df  - concatenated feature rows (station-major order, dropped NaN)
      feat_cols - feature column list (excludes WHTH_target/station_*)
      whth_ref  - 2h-resampled WHTH aligned to feats_df rows (physics 'current')
      blocks    - [(start_row, end_row_excl, station_label)] per station block
    """
    t0 = time.time()
    log._log("Engineering features...")

    df = df.sort_index()
    feats_list, whth_list = [], []
    for key, sub in df.groupby("station_key", sort=False):
        feats, whth_2h = _engineer_station_block(sub, log)
        feats["LATITUDE"] = sub["LATITUDE"].median()
        feats["LONGITUDE"] = sub["LONGITUDE"].median()
        feats["station_key"] = [key] * len(feats)   # scalar-key column: list, not scalar
        feats["station_label"] = sub["station_label"].iloc[0]
        feats = feats.dropna()
        feats_list.append(feats)
        whth_list.append(whth_2h.reindex(feats.index))

    feats_df = pd.concat(feats_list)
    whth_ref = pd.concat(whth_list)

    blocks = []
    pos = 0
    for key, sub in feats_df.groupby("station_key", sort=False):
        blocks.append((pos, pos + len(sub), sub["station_label"].iloc[0]))
        pos += len(sub)

    feat_cols = [c for c in feats_df.columns if c not in ("WHTH_target", "station_key", "station_label")]
    log._log(f"Features: {len(feat_cols)}, Samples: {len(feats_df):,}, Station blocks: {len(blocks)}")
    if blocks:
        sizes = [be - bs for bs, be, _ in blocks]
        log._log(f"Block sizes: min={min(sizes):,} median={int(np.median(sizes)):,} max={max(sizes):,}")
    log.step("Feature engineering", time.time() - t0)
    return feats_df, feat_cols, whth_ref, blocks

# =============================================================================
# PHYSICS CORRECTION
# =============================================================================

def physics_correct(whth_pred, peak_period=None, depth=None, whth_current=None):
    """P3: vectorized over arrays; returns (float, int) for scalar input and
    (ndarray, ndarray) for array input (n_violations per element)."""
    c = np.asarray(whth_pred, dtype=float)
    scalar = c.ndim == 0
    v = np.zeros(c.shape, dtype=int)

    neg = c < 0
    c = np.where(neg, 0.0, c); v += neg.astype(int)

    if peak_period is not None:
        pp = np.asarray(peak_period, dtype=float)
        mask = pp > 0.5
        mx = np.where(mask, (1.0/7.0) * G * pp**2 / (2*np.pi), np.inf)
        over = c > mx
        c = np.minimum(c, mx); v += over.astype(int)

    if depth is not None:
        d = np.asarray(depth, dtype=float)
        cap = np.where(d > 0, 0.78 * d, np.inf)
        over = c > cap
        c = np.minimum(c, cap); v += over.astype(int)

    if whth_current is not None:
        wc = np.asarray(whth_current, dtype=float)
        over = np.abs(c - wc) > 1.5
        c = np.where(over, wc + np.sign(c - wc) * 1.5, c)
        v += over.astype(int)

    return (float(c), int(v)) if scalar else (c, v)

# =============================================================================
# DATASETS / WINDOWS
# =============================================================================

class SeqDataset(Dataset):
    def __init__(self, X, y, L=48, H=1, valid=None):
        # valid: None (legacy contiguous — every start index) or a list/array of
        # explicit window start positions (station-aware windows).
        # P1: X/y converted to tensors ONCE (was a numpy->torch copy per sample).
        self.X = torch.as_tensor(np.asarray(X, dtype=np.float32))
        self.y = torch.as_tensor(np.asarray(y, dtype=np.float32))
        self.L=L; self.H=H; self.valid=valid
    def __len__(self):
        return len(self.valid) if self.valid is not None else max(0, len(self.X)-self.L-self.H+1)
    def __getitem__(self, i):
        s = self.valid[i] if self.valid is not None else i
        return self.X[s:s+self.L], self.y[s+self.L+self.H-1]

def valid_window_starts(blocks, a, b, index, max_step_h=WINDOW_MAX_STEP_H,
                        L=SEQ_LEN, H=STEPS_AHEAD):
    """All window start indices s with a <= s and s+L+H-1 <= b-1 (target row
    inside the split range) AND rows s..s+L+H-1 entirely inside one station
    block AND time-contiguous: every consecutive step inside the window must
    be <= max_step_h (3 h for the 2h cadence). Windows never span station
    boundaries and never bridge real time gaps."""
    starts = []
    for bs, be, _ in blocks:
        lo = max(a, bs)
        hi = min(b, be) - L - H + 1
        if hi <= lo:
            continue
        idx = index[bs:be]
        if len(idx) < L:
            continue
        d = idx.to_series().diff().dt.total_seconds().to_numpy(dtype=float) / 3600.0
        good = np.ones(len(idx), dtype=bool)
        good[1:] = d[1:] <= max_step_h
        win_ok = sliding_window_view(good, L).all(axis=1)  # win_ok[i] = rows i..i+L-1 contiguous
        i_lo = max(lo - bs, 0)
        i_hi = min(hi - bs, len(win_ok))
        starts.extend((np.nonzero(win_ok[i_lo:i_hi])[0] + i_lo + bs).tolist())
    return np.array(starts, dtype=np.int64)

def build_te_meta(feats_df, whth_ref, positions, whth_positions):
    """Per-sample metadata (raw, unscaled) for physics correction and per-station
    metrics. `positions` index the feature rows used for WPPE/DEPTH/station;
    `whth_positions` index whth_ref for the 'current' WHTH (2h before target)."""
    pos = np.asarray(positions)
    wpos = np.asarray(whth_positions)
    return {
        "wppe":   feats_df["WPPE"].iloc[pos].to_numpy(dtype=float) if "WPPE" in feats_df.columns else None,
        "depth":  feats_df["DEPTH"].iloc[pos].to_numpy(dtype=float) if "DEPTH" in feats_df.columns else None,
        "whth_current": whth_ref.iloc[wpos].to_numpy(dtype=float),
        "station": feats_df["station_label"].iloc[pos].to_numpy(),
        "time":   feats_df.index[wpos],   # forecast timestamp of each sample (for report CSVs)
    }

def _per_station_metrics(station_labels, acts, preds):
    """Per-station RMSE/R2 from aligned arrays (r2 needs >= 2 samples)."""
    out = {}
    s_labels = np.asarray(station_labels, dtype=str)
    acts = np.asarray(acts, dtype=float)
    preds = np.asarray(preds, dtype=float)
    for lab in np.unique(s_labels):
        m = s_labels == lab
        a, p = acts[m], preds[m]
        entry = {"n": int(m.sum()), "rmse": float(np.sqrt(mean_squared_error(a, p)))}
        entry["r2"] = float(r2_score(a, p)) if len(a) >= 2 else None
        out[lab] = entry
    return out

# =============================================================================
# MAIN — data prep + persistence baseline only (training lives in the driver)
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="WHTH data pipeline (data prep + baselines)")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--station", default=None,
                        help="optional single-mooring filter: 'LAT LON [DEPTH]' (DEPTH is ignored)")
    parser.add_argument("--no-impute", action="store_true",
                        help="disable short-gap imputation entirely")
    parser.add_argument("--impute-max-gap", type=int, default=IMPUTE_MAX_GAP_BINS,
                        help=f"max empty 2h-bin gap to impute (default {IMPUTE_MAX_GAP_BINS} = 24 h)")
    parser.add_argument("--no-qc-filter", action="store_true",
                        help="keep rows with WHTH_quality_control in {2,3,4} (default: drop them)")
    parser.add_argument("--seed", type=int, default=SEED, help="training RNG seed")
    parser.add_argument("--config", default=None,
                        help="optional JSON config; keys: impute_max_gap, seed, split, buffer")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    LOG = Logger(os.path.join(args.output, "pipeline.log"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LOG._log(f"Device: {device} | Station filter: {args.station or 'all'}")
    if torch.cuda.is_available():
        LOG._log(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB)")

    # M3: optional JSON config overlay
    cfg = {}
    cli_defaults = {"impute_max_gap": IMPUTE_MAX_GAP_BINS, "seed": SEED}
    if args.config:
        with open(args.config) as f:
            cfg = json.load(f)
        for k, v in cfg.items():
            if k in cli_defaults and getattr(args, k) == cli_defaults[k]:
                setattr(args, k, v)
                LOG._log(f"Config override: {k} = {v}")
        LOG._log(f"Config file: {args.config}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # 1. Load & impute
    df, load_stats = load_and_impute(args.input, LOG, station_filter=args.station,
                                     no_impute=args.no_impute,
                                     impute_max_gap=args.impute_max_gap,
                                     no_qc_filter=args.no_qc_filter)

    # 2. Feature engineering
    feats_df, feat_cols, whth_ref, blocks = engineer_features(df, LOG)
    global CURRENT_FEATURE_COLS_SHA
    CURRENT_FEATURE_COLS_SHA = _feature_cols_sha(feat_cols)

    # 3. Split (M3: overridable via config "split"/"buffer")
    N = len(feats_df)
    split_f = cfg.get("split", (0.80, 0.10, 0.10))
    if not (isinstance(split_f, (list, tuple)) and len(split_f) == 3
            and abs(sum(split_f) - 1.0) < 1e-6 and min(split_f) > 0):
        LOG._log(f"FATAL: config 'split' must be 3 positive fractions summing to 1 (got {split_f})")
        sys.exit(1)
    buffer = int(cfg.get("buffer", BUFFER))
    s80, s90 = int(split_f[0]*N), int((split_f[0]+split_f[1])*N)
    LOG._log(f"Split: {list(split_f)} | buffer: {buffer} rows")
    X_all = feats_df[feat_cols].values.astype(np.float32)
    y_all = feats_df["WHTH_target"].values.astype(np.float32)
    X_train, y_train = X_all[:s80], y_all[:s80]
    X_val,   y_val   = X_all[s80+buffer:s90], y_all[s80+buffer:s90]
    X_test,  y_test  = X_all[s90+buffer:], y_all[s90+buffer:]

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s   = scaler.transform(X_val)
    X_test_s  = scaler.transform(X_test)
    LOG._log(f"Train: {len(X_train_s):,} Val: {len(X_val_s):,} Test: {len(X_test_s):,}")

    # Save artifacts (the driver re-reads these for its cached prep)
    joblib.dump(scaler, os.path.join(args.output, "scaler.pkl"))
    with open(os.path.join(args.output, "feature_cols.json"), "w") as f:
        json.dump(feat_cols, f, indent=2)
    LOG._log(f"Artifacts saved: scaler.pkl, feature_cols.json -> {args.output}")

    # Station-aware, time-contiguous window starts (local to each split slice)
    tr_starts = valid_window_starts(blocks, 0, s80, feats_df.index)
    va_starts = valid_window_starts(blocks, s80+buffer, s90, feats_df.index) - (s80+buffer)
    te_starts_g = valid_window_starts(blocks, s90+buffer, N, feats_df.index)
    te_starts = te_starts_g - (s90+buffer)
    if len(tr_starts) == 0 or len(va_starts) == 0 or len(te_starts) == 0:
        LOG._log(f"FATAL: no valid windows in a split (train={len(tr_starts)} "
                 f"val={len(va_starts)} test={len(te_starts)}) — data too short?")
        sys.exit(1)
    LOG._log(f"Windows: train={len(tr_starts):,} val={len(va_starts):,} test={len(te_starts):,}")

    # Contiguity verification (regression check for the window semantics)
    all_starts_g = np.concatenate([tr_starts,
                                   va_starts + (s80+buffer),
                                   te_starts_g])
    d_hours = feats_df.index.to_series().diff().dt.total_seconds().to_numpy(dtype=float) / 3600.0
    w_steps = np.concatenate([d_hours[s+1:s+SEQ_LEN] for s in all_starts_g]) if len(all_starts_g) else np.array([])
    if len(w_steps):
        LOG._log(f"Window contiguity check: {len(w_steps):,} steps, max gap {np.nanmax(w_steps):.1f} h "
                 f"(limit {WINDOW_MAX_STEP_H} h) — {'OK' if np.nanmax(w_steps) <= WINDOW_MAX_STEP_H else 'VIOLATED'}")

    # Physics/eval metadata (window-based)
    te_meta_win = build_te_meta(feats_df, whth_ref, te_starts_g + SEQ_LEN - 1, te_starts_g + SEQ_LEN)

    # D1: record which mooring blocks contribute to each split
    split_by_mooring = {}
    for bs, be, lab in blocks:
        split_by_mooring[lab] = {
            "train": int(max(0, min(be, s80) - bs)),
            "val":   int(max(0, min(be, s90) - max(bs, s80+buffer))),
            "test":  int(max(0, be - max(bs, s90+buffer))),
        }

    # Persistence baseline (per-window, station-aware)
    pp = y_all[te_starts_g + SEQ_LEN - 1]
    aa = y_all[te_starts_g + SEQ_LEN]
    rmse_p = np.sqrt(mean_squared_error(aa, pp)); r2_p = r2_score(aa, pp)
    LOG._log(f"Persistence: RMSE={rmse_p:.4f}m R2={r2_p:.4f}")
    per_station_p = _per_station_metrics(te_meta_win["station"], aa, pp)

    results = {"Persistence": {"rmse": float(rmse_p), "r2": float(r2_p)}}
    per_station = {lab: {"Persistence": v} for lab, v in per_station_p.items()}

    out_results = dict(results)
    out_results["per_station"] = per_station
    out_results["config"] = {
        "mode": "data-prep",
        "station_filter": args.station or "all",
        "stations": len(blocks), "n_features": len(feat_cols),
        "n_train": int(len(X_train_s)), "n_val": int(len(X_val_s)), "n_test": int(len(X_test_s)),
        "windows_train": int(len(tr_starts)), "windows_val": int(len(va_starts)),
        "windows_test": int(len(te_starts)),
        "n_imputed": int(load_stats["n_imputed"]),
        "imputed_fraction": round(load_stats["n_imputed"] / max(1, load_stats["n_imputed"] + int(len(df))), 4),
        "n_qc_dropped": int(load_stats["n_qc_dropped"]),
        "moorings_in_data": int(load_stats["n_stations"]),
        "impute_max_gap_bins": int(args.impute_max_gap),
        "seed": int(args.seed),
        "split": [float(x) for x in split_f],
        "buffer": int(buffer),
        "train_start": str(feats_df.index[0]),
        "train_end": str(feats_df.index[s80-1]),
        "val_end": str(feats_df.index[s90-1]),
        "split_by_mooring": split_by_mooring,
        "note": "model training lives in outputs/runs/ (run_experiments.py + config/experiments.yaml)",
    }
    with open(os.path.join(args.output, "results.json"), "w") as f:
        json.dump(out_results, f, indent=2)
    LOG._log(f"Results saved: {os.path.join(args.output, 'results.json')}")
    LOG._log(f"Total session: {LOG.elapsed()}")
    LOG._log("PIPELINE COMPLETE")

if __name__ == "__main__":
    main()
