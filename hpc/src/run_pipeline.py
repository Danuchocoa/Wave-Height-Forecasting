#!/usr/bin/env python3
"""
run_pipeline.py — WHTH Prediction Pipeline for Bunya HPC

Adapted from WHTH_Prediction_Pipeline_Kaggle.ipynb for HPC deployment.
Removes Colab/Kaggle-specific code. Uses local /scratch paths.
Accepts CLI arguments for flexibility.

Usage (train, multi-station by default):
  python run_pipeline.py --input /scratch/user/$USER/imos_wave/cleaned_data_merged.csv \
                          --output /scratch/user/$USER/imos_wave/outputs \
                          --model all

Usage (single-station regime — reproduces the original pipeline):
  python run_pipeline.py --input ... --output ... --station "-19.3 147.62 28" --model all

Usage (predict with a trained model):
  python run_pipeline.py --mode predict --input ... --output ... \
                          --checkpoint_dir .../checkpoints --model gbr

Requirements:
  - Conda env 'deepseek_env' with PyTorch CUDA 12.4, transformers, peft, bitsandbytes
  - H100 GPU (3×80GB) via SLURM --gres=gpu:h100:3

Sources: UQ RCC hpc-docs (Bunya-User-Guide.md, conda-environment.md)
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
        # HF ecosystem (optional: only if --model llama)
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
        print(f"WARNING: HF packages missing (Llama model will be skipped): {hf_missing}")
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
from torch.optim import AdamW

from numpy.lib.stride_tricks import sliding_window_view

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit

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
# load — set by main()/run_predict() before training/loading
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
# MODEL: FastPatchTransformer
# =============================================================================

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=200):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.)/d_model))
        pe[:,0::2] = torch.sin(pos*div); pe[:,1::2] = torch.cos(pos*div)
        self.register_buffer("pe", pe.unsqueeze(0))
    def forward(self, x): return x + self.pe[:,:x.size(1),:]

class FastPatchTransformer(nn.Module):
    def __init__(self, n_feat, seq_len=48, patch_size=12, d_model=256, n_heads=8, n_layers=4, dropout=0.2):
        super().__init__()
        self.seq_len=seq_len; self.patch_size=patch_size
        self.n_patches = seq_len//patch_size; self.patch_dim = patch_size*n_feat
        self.proj = nn.Linear(self.patch_dim, d_model)
        self.pos_enc = PositionalEncoding(d_model)
        self.norm = nn.LayerNorm(d_model); self.drop = nn.Dropout(dropout)
        enc = nn.TransformerEncoderLayer(d_model, n_heads, d_model*4, dropout, "gelu", batch_first=True)
        self.encoder = nn.TransformerEncoder(enc, n_layers)
        w = np.linspace(0.1, 0.5, self.n_patches)
        self.pool_w = nn.Parameter(torch.tensor(w/w.sum(), dtype=torch.float32).view(1, self.n_patches, 1))
        self.head = nn.Sequential(nn.Linear(d_model, d_model//2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model//2, 1))
    def forward(self, x):
        B = x.shape[0]
        x = x.view(B, self.n_patches, self.patch_size, -1).reshape(B, self.n_patches, self.patch_dim)
        x = self.norm(self.pos_enc(self.proj(x))); x = self.drop(self.encoder(x))
        return self.head((x * torch.softmax(self.pool_w, dim=1)).sum(1)).squeeze(-1)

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

def train_fpt(X_train_s, y_train, X_val_s, y_val, X_test_s, y_test, device, out_dir, log,
              te_meta, epochs=80, batch_size=128,
              tr_starts=None, va_starts=None, te_starts=None, preds_path=None):
    BS=batch_size; LR=1e-3; EP=epochs; PAT=10
    t_ds = SeqDataset(X_train_s, y_train, valid=tr_starts)
    v_ds = SeqDataset(X_val_s, y_val, valid=va_starts)
    te_ds = SeqDataset(X_test_s, y_test, valid=te_starts)
    t_ldr = DataLoader(t_ds, BS, shuffle=True, drop_last=True)
    v_ldr = DataLoader(v_ds, BS, shuffle=False)
    te_ldr = DataLoader(te_ds, BS, shuffle=False)

    n_feat = X_train_s.shape[1]
    model = FastPatchTransformer(n_feat).to(device)
    log._log(f"FPT params: {sum(p.numel() for p in model.parameters()):,}")

    optim = AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, mode='min', factor=0.5, patience=5)
    crit = nn.MSELoss()

    best_val = float("inf"); pat = 0; hist = {"train":[], "val":[], "lr":[]}
    ckpt_path = os.path.join(out_dir, "fpt_epoch.pt")
    best_path = os.path.join(out_dir, "fpt_best.pt")

    # Resume from the last epoch checkpoint if a previous run was time-limited
    start_ep = 0
    if os.path.exists(ckpt_path):
        try:
            ck = torch.load(ckpt_path, weights_only=True)
            model.load_state_dict(ck["model"])
            optim.load_state_dict(ck["optimizer"])
            sched.load_state_dict(ck["scheduler"])
            best_val = float(ck.get("best_val", float("inf")))
            start_ep = int(ck.get("epoch", -1)) + 1
            log._log(f"FPT RESUME from {ckpt_path}: epoch {start_ep}, best val {best_val:.6f}")
        except Exception as e:
            log._log(f"FPT resume failed ({str(e)[:200]}); training from scratch")
            start_ep = 0

    for ep in range(start_ep, EP):
        model.train(); tr_l = 0.0
        for x, y in t_ldr:
            x, y = x.to(device), y.to(device); optim.zero_grad()
            loss = crit(model(x), y); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optim.step(); tr_l += loss.item()
        tr_l /= len(t_ldr); hist["train"].append(tr_l)

        model.eval(); v_l = 0.0
        with torch.no_grad():
            for x, y in v_ldr: v_l += crit(model(x.to(device)), y.to(device)).item()
        v_l /= len(v_ldr); hist["val"].append(v_l); sched.step(v_l)
        hist["lr"].append(float(optim.param_groups[0]["lr"]))

        improved = v_l < best_val
        if improved:
            best_val = v_l; pat = 0
            _atomic_save({"model": model.state_dict(), "n_feat": n_feat,
                          "feature_cols_sha": CURRENT_FEATURE_COLS_SHA}, best_path)
        else: pat += 1

        ckpt = {"epoch": ep, "model": model.state_dict(), "optimizer": optim.state_dict(),
                "scheduler": sched.state_dict(), "best_val": best_val}
        _atomic_save(ckpt, ckpt_path)

        if (ep+1) % 10 == 0 or ep == 0:
            log._log(f"FPT Ep {ep+1:3d} Tr {tr_l:.6f} Val {v_l:.6f} RMSE {math.sqrt(v_l):.4f} {'*BEST*' if improved else ''}")
        if pat >= PAT: log._log(f"FPT early stop @{ep+1}"); break
        clear_memory()

    try:
        ck = torch.load(best_path, weights_only=True)
        model.load_state_dict(ck["model"] if isinstance(ck, dict) and "model" in ck else ck)
    except Exception as e:
        log._log(f"WARNING: could not load best checkpoint ({str(e)[:120]}); using final weights")
    model.eval()
    preds, acts = [], []
    with torch.no_grad():
        for x, y in te_ldr: preds.extend(model(x.to(device)).cpu().numpy()); acts.extend(y.numpy())
    preds = np.array(preds); acts = np.array(acts)

    # Physics correction with raw peak period/depth per window (vectorized)
    preds_c, viol = physics_correct(preds,
                                    peak_period=te_meta["wppe"],
                                    depth=te_meta["depth"],
                                    whth_current=te_meta["whth_current"])
    n_viol = int(np.asarray(viol).sum())
    preds_c = np.array(preds_c)

    rmse = np.sqrt(mean_squared_error(acts, preds_c)); r2 = r2_score(acts, preds_c)
    per_station = _per_station_metrics(te_meta["station"], acts, preds_c)
    log._log(f"FPT: RMSE={rmse:.4f}m R2={r2:.4f} ({n_viol} physics corrections / {len(preds)} windows)")
    if preds_path:
        pd.DataFrame({
            "TIME": te_meta["time"], "station": te_meta["station"],
            "WHTH_pred_raw": preds, "WHTH_pred_corrected": preds_c,
            "n_violations": viol, "WHTH_actual": acts,
        }).to_csv(preds_path, index=False)
        log._log(f"Test predictions saved: {preds_path}")
    clear_memory()
    return rmse, r2, hist, per_station

# =============================================================================
# MODEL: Gradient Boosting
# =============================================================================

def train_gbr(X_train_s, y_train, X_test_s, y_test, feat_cols, out_dir, log, te_meta=None,
              te_starts=None, preds_path=None):
    param_dist = {"n_estimators":[300,500,700],"max_depth":[4,5,7],
                  "learning_rate":[0.01,0.03,0.05],"subsample":[0.7,0.8,1.0],"min_samples_leaf":[5,10,20]}
    gbr_base = GradientBoostingRegressor(random_state=42)
    # R6: TimeSeriesSplit — default KFold on time-ordered data validates fold 1
    # on EARLIER data than it trains on (mild temporal leakage)
    search = RandomizedSearchCV(gbr_base, param_dist, n_iter=15,
                                 cv=TimeSeriesSplit(n_splits=3),
                                 scoring="neg_root_mean_squared_error", n_jobs=-1, random_state=42)
    search.fit(X_train_s, y_train)
    log._log(f"GBR best: {search.best_params_}")

    gbr = search.best_estimator_
    joblib.dump({"model": gbr, "n_feat": len(feat_cols),
                 "feature_cols_sha": _feature_cols_sha(feat_cols)},
                os.path.join(out_dir, "gbr_model.pkl"))
    log._log(f"GBR model saved: {os.path.join(out_dir, 'gbr_model.pkl')}")

    preds = gbr.predict(X_test_s)
    # GBR predicts per ROW — te_meta must be row-aligned with X_test_s
    # (build_te_meta over np.arange(s90+BUFFER, N)), not window-based.
    if te_meta is not None and len(te_meta["whth_current"]) != len(preds):
        log._log(f"FATAL: train_gbr expects row-aligned te_meta "
                 f"({len(preds)} test rows, got {len(te_meta['whth_current'])} meta entries)")
        sys.exit(1)
    # Physics correction per row (GBR predicts per row, not per window; vectorized)
    if te_meta is not None:
        wppe, depth = te_meta["wppe"], te_meta["depth"]
        wc = te_meta["whth_current"]
    else:
        wppe = depth = None
        wc = np.concatenate([[y_test[0]], y_test[:-1]]) if len(y_test) else np.array([])
    preds_c, viol = physics_correct(preds, peak_period=wppe, depth=depth, whth_current=wc)
    n_viol = int(np.asarray(viol).sum())

    # D4: report GBR on the SAME window set as FPT/Llama/Persistence so the
    # metrics in results.json are comparable; row-wise kept as a secondary log.
    rmse_all = np.sqrt(mean_squared_error(y_test, preds_c))
    r2_all = r2_score(y_test, preds_c)
    if te_starts is not None and len(te_starts) > 0:
        wpos = te_starts + SEQ_LEN
        actw = y_test[wpos]
        predw = preds_c[wpos]
        rmse = np.sqrt(mean_squared_error(actw, predw))
        r2 = r2_score(actw, predw)
        per_station = (_per_station_metrics(te_meta["station"][wpos], actw, predw)
                       if te_meta is not None else {})
        log._log(f"GBR (windows): RMSE={rmse:.4f}m R2={r2:.4f} — "
                 f"all rows: RMSE={rmse_all:.4f}m R2={r2_all:.4f} "
                 f"({n_viol} physics corrections / {len(preds)} rows)")
    else:
        rmse, r2 = rmse_all, r2_all
        per_station = _per_station_metrics(te_meta["station"], y_test, preds_c) if te_meta is not None else {}
        log._log(f"GBR: RMSE={rmse:.4f}m R2={r2:.4f} ({n_viol} physics corrections / {len(preds)} rows)")

    # Feature importance
    imp = pd.DataFrame({"feature": feat_cols, "importance": gbr.feature_importances_}).sort_values("importance", ascending=False)
    imp.to_csv(os.path.join(out_dir, "feature_importance.csv"), index=False)

    # Report feed: save test predictions (window rows when te_starts given)
    if preds_path and te_meta is not None:
        if te_starts is not None and len(te_starts) > 0:
            wpos = te_starts + SEQ_LEN
        else:
            wpos = np.arange(len(preds_c))
        pd.DataFrame({
            "TIME": te_meta["time"][wpos], "station": te_meta["station"][wpos],
            "WHTH_pred_raw": preds[wpos], "WHTH_pred_corrected": preds_c[wpos],
            "n_violations": np.asarray(viol)[wpos], "WHTH_actual": y_test[wpos],
        }).to_csv(preds_path, index=False)
        log._log(f"Test predictions saved: {preds_path}")
    return rmse, r2, per_station

# =============================================================================
# MODEL: Llama-3.1-8B + QLoRA
# =============================================================================

def build_pllama(n_feat, hf_token, device, log):
    """Load Llama-3.1-8B in 4-bit, apply LoRA, build the PatchLlamaRegressor
    wrapper. Shared by train_llama and predict mode."""
    from transformers import AutoModelForCausalLM
    try:
        from transformers import BitsAndBytesConfig
    except ImportError:
        from transformers.quantizers import BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType

    if hf_token: os.environ["HF_TOKEN"] = hf_token

    # token=True reads from HF_TOKEN env var; token=None disables auth
    _token = hf_token if hf_token else True

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4")
    log._log("Loading Llama-3.1-8B in 4-bit...")

    # transformers v5 uses dtype=; v4 uses torch_dtype=. Try v5 first.
    # device_map={"":0} pins ALL modules to cuda:0 (device_map="auto"
    # scattered some modules to CPU on MIG slices -> device mismatch)
    load_kwargs = dict(quantization_config=bnb, device_map={"": 0}, token=_token)
    try:
        base = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.1-8B",
                                                    dtype=torch.bfloat16, **load_kwargs)
    except TypeError:
        base = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.1-8B",
                                                    torch_dtype=torch.bfloat16, **load_kwargs)

    base = prepare_model_for_kbit_training(base)
    base.config.use_cache = False

    lora_cfg = LoraConfig(task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16, lora_dropout=0.1,
                           target_modules=["q_proj","k_proj","v_proj","o_proj"], bias="none")
    llm = get_peft_model(base, lora_cfg)
    n_tr = sum(p.numel() for p in llm.parameters() if p.requires_grad)
    log._log(f"Llama loaded: {n_tr:,} trainable params")

    # PatchLlamaRegressor
    class PatchLlamaRegressor(nn.Module):
        def __init__(self, llama_model, n_feat, seq_len=48, patch_size=12, hidden=4096):
            super().__init__()
            self.seq_len=seq_len; self.patch_size=patch_size
            self.n_patches=seq_len//patch_size; self.patch_dim=patch_size*n_feat
            self.proj=nn.Linear(self.patch_dim,hidden)
            self.pos_emb=nn.Parameter(torch.randn(1,self.n_patches,hidden)*0.02)
            self.norm=nn.LayerNorm(hidden); self.llama=llama_model
            self.head=nn.Sequential(nn.Linear(hidden,256),nn.GELU(),nn.Dropout(0.1),nn.Linear(256,1))
        def forward(self,x):
            B=x.shape[0]; x=x.view(B,self.n_patches,self.patch_size,-1).reshape(B,self.n_patches,self.patch_dim)
            x=self.norm(self.proj(x)+self.pos_emb)
            out=self.llama(inputs_embeds=x,output_hidden_states=True,use_cache=False)
            return self.head(out.hidden_states[-1].mean(1)).squeeze(-1)

    for p in llm.base_model.parameters(): p.requires_grad = False
    pllama = PatchLlamaRegressor(llm, n_feat)

    # Move wrapper layers to the GPU (base Llama already pinned by device_map)
    # This was the CPU/cuda mismatch: proj/norm/head/pos_emb stayed on CPU
    pllama.proj = pllama.proj.to(device)
    pllama.norm = pllama.norm.to(device)
    pllama.head = pllama.head.to(device)
    pllama.pos_emb = torch.nn.Parameter(pllama.pos_emb.detach().to(device))
    log._log(f"PatchLlamaRegressor placed on {device}")
    return pllama

def train_llama(X_train_s, y_train, X_val_s, y_val, X_test_s, y_test,
                device, out_dir, hf_token, log, te_meta, epochs=50, batch_size=4,
                tr_starts=None, va_starts=None, te_starts=None, preds_path=None):
    try:
        pllama = build_pllama(X_train_s.shape[1], hf_token, device, log)

        # Training: ceiling 50, min 10 epochs, early stop (patience 5) only after min
        BS=batch_size; EP_LLM=epochs; PAT_LLM=5; MIN_LLM=10
        t_ds=SeqDataset(X_train_s,y_train,valid=tr_starts)
        v_ds=SeqDataset(X_val_s,y_val,valid=va_starts)
        te_ds=SeqDataset(X_test_s,y_test,valid=te_starts)
        t2=DataLoader(t_ds,BS,shuffle=True,drop_last=True); v2=DataLoader(v_ds,BS); te2=DataLoader(te_ds,BS)
        log._log(f"Llama batches: train={len(t2)} val={len(v2)}")

        optim2 = AdamW(filter(lambda p:p.requires_grad,pllama.parameters()), lr=1e-4, weight_decay=1e-3)
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(optim2, T_max=EP_LLM)
        crit2 = nn.MSELoss()
        best_v2 = float("inf"); pat2 = 0; best_path = os.path.join(out_dir, "pllama_best.pt")

        # Trainable-only state dict: base Llama is FROZEN, so only LoRA
        # adapters + wrapper layers need saving. Saving the full quantized
        # state_dict breaks resume (bitsandbytes internals: absmax/quant_state).
        def _trainable_sd(model):
            tr = {n for n, p in model.named_parameters() if p.requires_grad}
            return {k: v for k, v in model.state_dict().items() if k in tr}

        # Resume from best checkpoint if a previous run was time-limited
        start_ep = 0
        if os.path.exists(best_path):
            try:
                ck = torch.load(best_path, weights_only=True)
                ck_model = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
                tr_names = {n for n, p in pllama.named_parameters() if p.requires_grad}
                filtered = {k: v for k, v in ck_model.items() if k in tr_names}
                if not filtered:
                    raise RuntimeError("no trainable keys matched")
                pllama.load_state_dict(filtered, strict=False)
                if isinstance(ck, dict) and "epoch" in ck:
                    start_ep = int(ck.get("epoch", -1)) + 1
                    best_v2 = float(ck.get("best_val", float("inf")))
                    log._log(f"RESUMED from {best_path}: epoch {start_ep}, best val {best_v2:.6f}")
                else:
                    log._log(f"RESUMED weights from {best_path} (legacy format, epoch unknown)")
            except Exception as e:
                log._log(f"Resume failed ({str(e)[:200]}); training from scratch")
                start_ep = 0

        for ep in range(start_ep, EP_LLM):
            pllama.train(); tr2=0.0
            for x,y in t2:
                x,y=x.to(device),y.to(device); optim2.zero_grad()
                loss=crit2(pllama(x),y); loss.backward()
                torch.nn.utils.clip_grad_norm_(pllama.parameters(),1.0); optim2.step(); tr2+=loss.item()
            tr2/=len(t2)
            pllama.eval(); v2_l=0.0
            with torch.no_grad():
                for x,y in v2: v2_l+=crit2(pllama(x.to(device)),y.to(device)).item()
            v2_l/=len(v2); sched2.step()
            improved=v2_l<best_v2
            if improved:
                best_v2=v2_l; pat2=0
                _atomic_save({"epoch": ep, "model": _trainable_sd(pllama), "best_val": best_v2,
                              "n_feat": X_train_s.shape[1],
                              "feature_cols_sha": CURRENT_FEATURE_COLS_SHA}, best_path)
            else: pat2+=1
            log._log(f"LLAMA Ep {ep+1:3d} Tr {tr2:.6f} Val {v2_l:.6f} RMSE {math.sqrt(v2_l):.4f} {'*BEST*' if improved else ''}")
            if (ep+1)>=MIN_LLM and pat2>=PAT_LLM:
                log._log(f"Llama early stop @{ep+1} (min {MIN_LLM} reached, patience {PAT_LLM} exhausted)")
                break
            clear_memory()

        ck_best = torch.load(best_path, weights_only=True)
        ck_best = ck_best["model"] if isinstance(ck_best, dict) and "model" in ck_best else ck_best
        tr_names = {n for n, p in pllama.named_parameters() if p.requires_grad}
        pllama.load_state_dict({k: v for k, v in ck_best.items() if k in tr_names}, strict=False)
        pllama.eval()
        preds2,acts2=[],[]
        with torch.no_grad():
            for x,y in te2: preds2.extend(pllama(x.to(device)).cpu().numpy()); acts2.extend(y.numpy())
        preds2=np.array(preds2); acts2=np.array(acts2)

        # Physics correction with raw peak period/depth per window (vectorized)
        preds2_c, viol = physics_correct(preds2,
                                         peak_period=te_meta["wppe"],
                                         depth=te_meta["depth"],
                                         whth_current=te_meta["whth_current"])
        n_viol = int(np.asarray(viol).sum())
        rmse=np.sqrt(mean_squared_error(acts2,preds2_c)); r2=r2_score(acts2,preds2_c)
        per_station = _per_station_metrics(te_meta["station"], acts2, preds2_c)
        log._log(f"LLAMA: RMSE={rmse:.4f}m R2={r2:.4f} ({n_viol} physics corrections / {len(preds2)} windows)")
        if preds_path:
            pd.DataFrame({
                "TIME": te_meta["time"], "station": te_meta["station"],
                "WHTH_pred_raw": preds2, "WHTH_pred_corrected": preds2_c,
                "n_violations": viol, "WHTH_actual": acts2,
            }).to_csv(preds_path, index=False)
            log._log(f"Test predictions saved: {preds_path}")
        clear_memory()
        return rmse, r2, per_station

    except Exception as e:
        log._log(f"Llama FAILED: {e}")
        # Print the chained root cause (transformers wraps errors)
        cause = e.__cause__ or e.__context__
        if cause is not None:
            log._log(f"  Root cause: {type(cause).__name__}: {cause}")
        return float("nan"), float("nan"), {}

# =============================================================================
# PREDICT MODE
# =============================================================================

def run_predict(args, LOG, ckpt_dir, device):
    """Load a trained model + scaler and produce forecasts for --input.

    Artifacts expected in ckpt_dir: scaler.pkl, feature_cols.json and the
    model file for --model (fpt_best.pt / gbr_model.pkl / pllama_best.pt).
    Output: predictions.csv in --output.
    """
    if args.model not in ("fpt", "gbr", "llama"):
        LOG._log(f"FATAL: predict mode requires --model fpt|gbr|llama (got '{args.model}')")
        sys.exit(1)

    scaler_path = os.path.join(ckpt_dir, "scaler.pkl")
    cols_path   = os.path.join(ckpt_dir, "feature_cols.json")
    model_files = {"fpt":   os.path.join(ckpt_dir, "fpt_best.pt"),
                   "gbr":   os.path.join(ckpt_dir, "gbr_model.pkl"),
                   "llama": os.path.join(ckpt_dir, "pllama_best.pt")}
    for p in (scaler_path, cols_path, model_files[args.model]):
        if not os.path.exists(p):
            LOG._log(f"FATAL: missing artifact {p} (run train mode first)")
            sys.exit(1)

    df, load_stats = load_and_impute(args.input, LOG, station_filter=args.station,
                                     no_impute=args.no_impute,
                                     impute_max_gap=args.impute_max_gap,
                                     no_qc_filter=args.no_qc_filter)
    feats_df, feat_cols_live, whth_ref, blocks = engineer_features(df, LOG)

    with open(cols_path) as f:
        saved_cols = json.load(f)
    if saved_cols != feat_cols_live:
        extra   = sorted(set(feat_cols_live) - set(saved_cols))
        missing = sorted(set(saved_cols) - set(feat_cols_live))
        LOG._log(f"FATAL: feature column mismatch vs {cols_path}")
        LOG._log(f"  extra in data:   {extra}")
        LOG._log(f"  missing in data: {missing}")
        LOG._log(f"  saved: {len(saved_cols)} cols, data: {len(feat_cols_live)} cols")
        sys.exit(1)
    feat_cols = saved_cols
    n_feat = len(feat_cols)
    global CURRENT_FEATURE_COLS_SHA
    CURRENT_FEATURE_COLS_SHA = _feature_cols_sha(feat_cols)

    # D5: validate checkpoint metadata before the confusing shape errors
    def _check_ckpt_meta(meta_dict, what):
        if not isinstance(meta_dict, dict):
            return  # legacy format without metadata — shape check still applies below
        sha = meta_dict.get("feature_cols_sha")
        nf = meta_dict.get("n_feat")
        if sha and sha != CURRENT_FEATURE_COLS_SHA:
            LOG._log(f"FATAL: {what} was trained on a different feature set "
                     f"(sha {sha} vs current {CURRENT_FEATURE_COLS_SHA})")
            sys.exit(1)
        if nf is not None and int(nf) != n_feat:
            LOG._log(f"FATAL: {what} expects {int(nf)} features but data has {n_feat}")
            sys.exit(1)

    scaler = joblib.load(scaler_path)
    if getattr(scaler, "n_features_in_", n_feat) != n_feat:
        LOG._log(f"FATAL: scaler expects {scaler.n_features_in_} features but feature_cols.json has {n_feat}")
        sys.exit(1)

    X_all = feats_df[feat_cols].values.astype(np.float32)
    X_s = scaler.transform(X_all)
    y_placeholder = feats_df["WHTH_target"].values.astype(np.float32)

    starts = valid_window_starts(blocks, 0, len(X_all), feats_df.index)
    if len(starts) == 0:
        LOG._log("FATAL: no valid prediction windows (data too short?)")
        sys.exit(1)
    # D2: --predict-from keeps only windows whose forecast time is on/after the
    # cutoff (operational rolling forecasts without re-featurizing a time range)
    if args.predict_from:
        cutoff = pd.Timestamp(args.predict_from)
        forecast_times = feats_df.index[starts + SEQ_LEN + STEPS_AHEAD - 1]
        keep = forecast_times >= cutoff
        LOG._log(f"Predict-from {cutoff}: keeping {int(keep.sum()):,} of {len(starts):,} windows")
        starts = starts[keep]
        if len(starts) == 0:
            LOG._log("FATAL: --predict-from leaves no windows")
            sys.exit(1)
    te_meta = build_te_meta(feats_df, whth_ref, starts + SEQ_LEN - 1, starts + SEQ_LEN)
    LOG._log(f"Predict: {len(starts):,} windows across {len(blocks)} station block(s) "
             f"(rows not in any window act as context/warm-up only)")

    if args.model == "gbr":
        loaded = joblib.load(model_files["gbr"])
        _check_ckpt_meta(loaded, "gbr_model.pkl")
        gbr = loaded["model"] if isinstance(loaded, dict) and "model" in loaded else loaded
        raw = gbr.predict(X_s[starts + SEQ_LEN - 1]).astype(float)
    elif args.model == "fpt":
        model = FastPatchTransformer(n_feat).to(device)
        ck = torch.load(model_files["fpt"], weights_only=True)
        _check_ckpt_meta(ck, "fpt_best.pt")
        model.load_state_dict(ck["model"] if isinstance(ck, dict) and "model" in ck else ck)
        model.eval()
        te_ds = SeqDataset(X_s, y_placeholder, valid=starts)
        te_ldr = DataLoader(te_ds, 128, shuffle=False)
        raw = []
        with torch.no_grad():
            for x, _ in te_ldr: raw.extend(model(x.to(device)).cpu().numpy())
        raw = np.array(raw)
    else:  # llama
        pllama = build_pllama(n_feat, args.hf_token, device, LOG)
        ck = torch.load(model_files["llama"], weights_only=True)
        _check_ckpt_meta(ck, "pllama_best.pt")
        ck_model = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        tr_names = {n for n, p in pllama.named_parameters() if p.requires_grad}
        pllama.load_state_dict({k: v for k, v in ck_model.items() if k in tr_names}, strict=False)
        pllama.eval()
        te_ds = SeqDataset(X_s, y_placeholder, valid=starts)
        te_ldr = DataLoader(te_ds, 4, shuffle=False)
        raw = []
        with torch.no_grad():
            for x, _ in te_ldr: raw.extend(pllama(x.to(device)).cpu().numpy())
        raw = np.array(raw)

    preds_c, viol = physics_correct(np.asarray(raw, dtype=float),
                                    peak_period=te_meta["wppe"],
                                    depth=te_meta["depth"],
                                    whth_current=te_meta["whth_current"])
    n_viol = list(np.asarray(viol))

    out = pd.DataFrame({
        "TIME": feats_df.index[starts + SEQ_LEN + STEPS_AHEAD - 1],
        "station": te_meta["station"],
        "LATITUDE": feats_df["LATITUDE"].iloc[starts + SEQ_LEN - 1].to_numpy(),
        "LONGITUDE": feats_df["LONGITUDE"].iloc[starts + SEQ_LEN - 1].to_numpy(),
        "DEPTH": feats_df["DEPTH"].iloc[starts + SEQ_LEN - 1].to_numpy(),
        "WHTH_pred_raw": np.asarray(raw, dtype=float),
        "WHTH_pred_corrected": preds_c,
        "n_violations": n_viol,
    })
    out.to_csv(os.path.join(args.output, "predictions.csv"), index=False)
    LOG._log(f"Predictions saved: {os.path.join(args.output, 'predictions.csv')} "
             f"({len(out):,} forecasts, {sum(n_viol)} physics corrections "
             f"= {100*sum(n_viol)/max(1, len(n_viol)):.1f}%)")
    LOG._log(f"Predict session complete [{LOG.elapsed()}]")

# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="WHTH Prediction Pipeline for Bunya HPC")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--checkpoint_dir", default=None)
    parser.add_argument("--mode", default="train", choices=["train", "predict"])
    parser.add_argument("--model", default="all", choices=["all","fpt","gbr","llama"],
                        help="train: all|fpt|gbr|llama; predict: fpt|gbr|llama (no 'all')")
    parser.add_argument("--station", default=None,
                        help="optional single-mooring filter: 'LAT LON [DEPTH]' (e.g. '-19.3 147.62 28'; DEPTH is ignored)")
    parser.add_argument("--no-impute", action="store_true",
                        help="disable short-gap imputation entirely")
    parser.add_argument("--impute-max-gap", type=int, default=IMPUTE_MAX_GAP_BINS,
                        help=f"max empty 2h-bin gap to impute (default {IMPUTE_MAX_GAP_BINS} = 24 h)")
    parser.add_argument("--no-qc-filter", action="store_true",
                        help="keep rows with WHTH_quality_control in {2,3,4} (default: drop them)")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--llama_batch_size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=SEED, help="training RNG seed")
    parser.add_argument("--config", default=None,
                        help="optional JSON config; keys: epochs, batch_size, llama_batch_size, "
                             "impute_max_gap, seed, split [train,val,test], buffer. CLI wins.")
    parser.add_argument("--predict-from", default=None,
                        help="predict mode only: keep windows whose forecast time >= this ISO timestamp")
    parser.add_argument("--hf_token", default=None)
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    ckpt_dir = args.checkpoint_dir or os.path.join(args.output, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    LOG = Logger(os.path.join(args.output, "pipeline.log"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LOG._log(f"Device: {device}")
    LOG._log(f"Mode: {args.mode} | Model: {args.model} | Station filter: {args.station or 'all'}")
    if torch.cuda.is_available():
        LOG._log(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB)")

    # M3: optional JSON config overlay — config provides defaults, CLI wins
    # (a key is applied only if its CLI value still equals the parser default).
    cfg = {}
    cli_defaults = {"epochs": 80, "batch_size": 128, "llama_batch_size": 4,
                    "impute_max_gap": IMPUTE_MAX_GAP_BINS, "seed": SEED}
    if args.config:
        with open(args.config) as f:
            cfg = json.load(f)
        for k, v in cfg.items():
            if k in cli_defaults and getattr(args, k) == cli_defaults[k]:
                setattr(args, k, v)
                LOG._log(f"Config override: {k} = {v}")
        for k in cfg:
            if k not in cli_defaults and k not in ("split", "buffer"):
                LOG._log(f"WARNING: unknown config key ignored: {k}")
        LOG._log(f"Config file: {args.config}")

    # R5: seed training RNGs (imputation keeps its own fixed seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if args.mode == "predict":
        run_predict(args, LOG, ckpt_dir, device)
        return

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

    # Save artifacts for predict mode
    joblib.dump(scaler, os.path.join(ckpt_dir, "scaler.pkl"))
    with open(os.path.join(ckpt_dir, "feature_cols.json"), "w") as f:
        json.dump(feat_cols, f, indent=2)
    LOG._log(f"Artifacts saved: scaler.pkl, feature_cols.json -> {ckpt_dir}")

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

    # Physics/eval metadata (windows for FPT/Llama, rows for GBR)
    te_meta_win  = build_te_meta(feats_df, whth_ref, te_starts_g + SEQ_LEN - 1, te_starts_g + SEQ_LEN)
    row_pos = np.arange(s90+buffer, N)
    te_meta_rows = build_te_meta(feats_df, whth_ref, row_pos, row_pos)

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

    results = {"Persistence": (rmse_p, r2_p)}
    per_station = {lab: {"Persistence": v} for lab, v in per_station_p.items()}

    # 4. Train models
    fpt_hist = None
    if args.model in ("all", "fpt"):
        rmse, r2, hist, ps = train_fpt(X_train_s, y_train, X_val_s, y_val, X_test_s, y_test,
                                       device, ckpt_dir, LOG, te_meta_win,
                                       epochs=args.epochs, batch_size=args.batch_size,
                                       tr_starts=tr_starts, va_starts=va_starts, te_starts=te_starts,
                                       preds_path=os.path.join(args.output, "predictions_FastPatchTransformer.csv"))
        results["FastPatchTransformer"] = (rmse, r2)
        # M5: the training history is now recorded instead of discarded
        fpt_hist = {"train": [float(x) for x in hist["train"]],
                    "val": [float(x) for x in hist["val"]],
                    "lr": [float(x) for x in hist.get("lr", [])]}
        for lab, v in ps.items(): per_station.setdefault(lab, {})["FastPatchTransformer"] = v

    if args.model in ("all", "gbr"):
        rmse, r2, ps = train_gbr(X_train_s, y_train, X_test_s, y_test, feat_cols,
                                 ckpt_dir, LOG, te_meta_rows, te_starts=te_starts,
                                 preds_path=os.path.join(args.output, "predictions_GradientBoosting.csv"))
        results["GradientBoosting"] = (rmse, r2)
        for lab, v in ps.items(): per_station.setdefault(lab, {})["GradientBoosting"] = v

    if args.model in ("all", "llama"):
        rmse, r2, ps = train_llama(X_train_s, y_train, X_val_s, y_val, X_test_s, y_test,
                                   device, ckpt_dir, args.hf_token, LOG, te_meta_win,
                                   epochs=args.epochs, batch_size=args.llama_batch_size,
                                   tr_starts=tr_starts, va_starts=va_starts, te_starts=te_starts,
                                   preds_path=os.path.join(args.output, "predictions_Llama-3.1-8B+LoRA.csv"))
        if not np.isnan(rmse):
            results["Llama-3.1-8B+LoRA"] = (rmse, r2)
            for lab, v in ps.items(): per_station.setdefault(lab, {})["Llama-3.1-8B+LoRA"] = v

    # 5. Save results
    LOG._log("="*60)
    LOG._log("FINAL RESULTS")
    LOG._log("="*60)
    for name, (rmse, r2) in results.items():
        LOG._log(f"  {name:30s} RMSE={rmse:.4f}m R2={r2:.4f}")

    out_results = {k: {"rmse": float(v[0]), "r2": float(v[1])} for k, v in results.items()}
    out_results["per_station"] = {
        lab: {m: {"n": v["n"], "rmse": v["rmse"], "r2": v["r2"]} for m, v in ms.items()}
        for lab, ms in per_station.items()}
    out_results["config"] = {
        "mode": "train", "model": args.model,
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
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "llama_batch_size": int(args.llama_batch_size),
        "split": [float(x) for x in split_f],
        "buffer": int(buffer),
        "train_start": str(feats_df.index[0]),
        "train_end": str(feats_df.index[s80-1]),
        "val_end": str(feats_df.index[s90-1]),
        "split_by_mooring": split_by_mooring,
        "fpt_history": fpt_hist,
    }
    with open(os.path.join(args.output, "results.json"), "w") as f:
        json.dump(out_results, f, indent=2)
    LOG._log(f"Results saved: {os.path.join(args.output, 'results.json')}")
    LOG._log(f"Total session: {LOG.elapsed()}")
    LOG._log("PIPELINE COMPLETE")

if __name__ == "__main__":
    main()
