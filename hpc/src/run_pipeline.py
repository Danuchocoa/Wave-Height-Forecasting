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

import argparse, os, sys, time, json, math, gc, warnings
from pathlib import Path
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import RandomizedSearchCV

warnings.filterwarnings("ignore")

# =============================================================================
# LOGGING UTILITY
# =============================================================================

class Logger:
    def __init__(self, log_path=None):
        self.start_time = time.time()
        self.log_path = log_path
        self._log(f"SESSION START {datetime.now().isoformat()}")
    def _log(self, msg):
        stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{stamp}] {msg}"
        print(line, flush=True)
        if self.log_path:
            with open(self.log_path, "a") as f: f.write(line + "\n")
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

# =============================================================================
# CONFIGURATION
# =============================================================================
G = 9.81; EPS = 1e-8
SEQ_LEN = 48; PATCH_SIZE = 12; STEPS_AHEAD = 1; BUFFER = 48

FEATURE_BASE = ["WWSH","SWSH","WPPE","WWPP","SWPP","WPTH","WPMH","WPTE","DEPTH"]
DIR_VARS     = ["WPDI", "WWPD", "SWPD"]
LAGS         = [1, 2, 3, 6, 12, 24]

# Station grouping (multi-station support): rounded coordinate keys
STATION_LAT_PREC   = 3    # ~110 m grouping
STATION_LON_PREC   = 3
STATION_DEPTH_PREC = 0    # whole metres
NO_COORD_STATION   = "no_coords"

# =============================================================================
# DATA LOADING
# =============================================================================

def station_key_of(lat, lon, depth):
    """Rounded (LAT, LON, DEPTH) tuple; NaN coords -> NO_COORD_STATION sentinel."""
    if pd.isna(lat) or pd.isna(lon):
        return NO_COORD_STATION
    d = round(float(depth), STATION_DEPTH_PREC) if pd.notna(depth) else float("nan")
    return (round(float(lat), STATION_LAT_PREC), round(float(lon), STATION_LON_PREC), d)

def station_label(key):
    """f"{lat:.3f}_{lon:.3f}_{depth:.0f}" or NO_COORD_STATION."""
    if key == NO_COORD_STATION:
        return NO_COORD_STATION
    lat, lon, d = key
    d_str = f"{d:.0f}" if not math.isnan(d) else "nan"
    return f"{lat:.3f}_{lon:.3f}_{d_str}"

def _add_station_key(df, log):
    """Adds df['station_key'] (tuple) and df['station_label'] (str).

    - If LATITUDE/LONGITUDE columns are missing, synthesizes 0.0 and logs a
      warning (old single-station CSVs keep running as one station).
    - Rows with NaN lat/lon are dropped and counted.
    - NaN DEPTH is filled with the station median (by lat/lon pair), then the
      global median, then 0.0.
    """
    for c in ("LATITUDE", "LONGITUDE"):
        if c not in df.columns:
            log._log(f"WARNING: '{c}' column missing — treating file as one station ({c}=0.0)")
            df[c] = 0.0
        else:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if "DEPTH" not in df.columns:
        log._log("WARNING: 'DEPTH' column missing — using 0.0")
        df["DEPTH"] = 0.0
    else:
        df["DEPTH"] = pd.to_numeric(df["DEPTH"], errors="coerce")

    n_before = len(df)
    df = df.dropna(subset=["LATITUDE", "LONGITUDE"])
    if len(df) < n_before:
        log._log(f"Dropped {n_before - len(df):,} rows with NaN coordinates")

    df["station_key"] = [station_key_of(*v)
                         for v in df[["LATITUDE", "LONGITUDE", "DEPTH"]].itertuples(index=False, name=None)]
    nan_mask = df["DEPTH"].isna()
    if nan_mask.any():
        med = df.groupby(["LATITUDE", "LONGITUDE"])["DEPTH"].transform("median")
        df.loc[nan_mask, "DEPTH"] = med.loc[nan_mask]
        still = df["DEPTH"].isna()
        if still.any():
            gmed = df["DEPTH"].median()
            df.loc[still, "DEPTH"] = gmed if pd.notna(gmed) else 0.0
        df["station_key"] = [station_key_of(*v)
                             for v in df[["LATITUDE", "LONGITUDE", "DEPTH"]].itertuples(index=False, name=None)]
    df["station_label"] = df["station_key"].map(station_label)
    return df

def load_and_impute(data_path, log, station_filter=None):
    t0 = time.time()
    log._log(f"Loading: {data_path}")
    df = pd.read_csv(data_path, low_memory=False, na_values=[""])
    df["TIME"] = pd.to_datetime(df["TIME"], errors="coerce")
    df = df.set_index("TIME").sort_index()
    log._log(f"Loaded: {len(df):,} records, {df.shape[1]} cols")

    # Multi-station support: assign rounded coordinate keys
    df = _add_station_key(df, log)
    stations = df.groupby("station_key", sort=False)
    log._log(f"Stations detected: {stations.ngroups}")

    # Optional single-station filter (reproduces the original single-station regime)
    if station_filter is not None:
        parts = [float(p) for p in station_filter.split()]
        if len(parts) not in (2, 3):
            log._log("FATAL: --station expects 'LAT LON [DEPTH]'")
            sys.exit(1)
        target = station_key_of(parts[0], parts[1], parts[2] if len(parts) == 3 else float("nan"))
        if target == NO_COORD_STATION:
            df = df[df["station_key"] == NO_COORD_STATION]
        else:
            def _match(k):
                if k == NO_COORD_STATION:
                    return False
                if k[:2] != target[:2]:
                    return False
                if (not math.isnan(target[2])) and (not math.isnan(k[2])) and k[2] != target[2]:
                    return False
                return True
            df = df[df["station_key"].map(_match)]
        if len(df) == 0:
            log._log("FATAL: --station filter matched no rows. Available stations:")
            for key, n in stations.size().head(10).items():
                log._log(f"  {station_label(key):30s} {n:,} rows")
            sys.exit(1)
        log._log(f"Station filter applied: {station_label(target)} ({len(df):,} rows)")

    # Per-station, per-year imputation (was: global single-series imputation)
    if "_is_imputed" not in df.columns:
        df["_is_imputed"] = False

    # Global 2011-2014 monthly stats (fallback for stations with little reference data)
    ref_global = df[df.index.year.isin([2011, 2012, 2013, 2014])]["WHTH"].dropna()
    if len(ref_global) > 0:
        g_monthly_mean = ref_global.groupby(ref_global.index.month).mean()
        g_monthly_std  = ref_global.groupby(ref_global.index.month).std().fillna(0.1)
    else:
        g_monthly_mean, g_monthly_std = None, None

    np.random.seed(42)
    imputed_rows = []
    n_imputed_stations = 0
    for key, sub in df.groupby("station_key", sort=False):
        missing = []
        for yr in range(2007, 2026):
            m = sub.index.year == yr
            if m.sum() > 0 and sub.loc[m, "WHTH"].notna().sum() == 0:
                missing.append(yr)
        if not missing:
            continue

        # Station's own 2011-2014 monthly stats; fall back to global
        ref_sub = sub[sub.index.year.isin([2011, 2012, 2013, 2014])]["WHTH"].dropna()
        ref_by_month = ref_sub.groupby(ref_sub.index.month)
        if len(ref_by_month) >= 2:
            monthly_mean = ref_by_month.mean()
            monthly_std  = ref_by_month.std().fillna(0.1)
        elif g_monthly_mean is not None:
            monthly_mean, monthly_std = g_monthly_mean, g_monthly_std
        else:
            continue  # no reference data anywhere — skip this station

        lat = sub["LATITUDE"].median()
        lon = sub["LONGITUDE"].median()
        depth = sub["DEPTH"].median()
        log._log(f"Imputing station {station_label(key)}: missing years {missing}")
        for yr in missing:
            tr = pd.date_range(f"{yr}-01-01", f"{yr}-12-31 22:00:00", freq="2h",
                              tz="UTC" if df.index.tz else None)
            for ts in tr:
                m = ts.month
                mu = monthly_mean.get(m, 1.0)
                sig = monthly_std.get(m, 0.3)
                whth = max(0.03, np.random.normal(mu, sig * 0.6))
                imputed_rows.append({"TIME": ts, "WHTH": whth, "WWSH": whth * 0.75,
                                     "SWSH": whth * 0.12, "WPPE": 4.5 + whth * 0.4,
                                     "WPTH": 4.0 + whth * 0.3, "LATITUDE": lat,
                                     "LONGITUDE": lon, "DEPTH": depth,
                                     "_is_imputed": True})
        n_imputed_stations += 1

    if imputed_rows:
        df_imp = pd.DataFrame(imputed_rows).set_index("TIME")
        for c in df.columns:
            if c not in df_imp.columns: df_imp[c] = np.nan
        df = pd.concat([df, df_imp[df.columns]]).sort_index()
        log._log(f"Imputed {len(df_imp):,} records across {n_imputed_stations} station(s)")

    log.step("Data loading", time.time() - t0)
    return df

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

    # Direction sin/cos
    for dv in DIR_VARS:
        if dv in sub.columns:
            s = sub[dv].resample("2h").mean()
            feats[f"{dv}_sin"] = np.sin(np.deg2rad(s.fillna(0)))
            feats[f"{dv}_cos"] = np.cos(np.deg2rad(s.fillna(0)))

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
        feats["station_key"] = [key] * len(feats)   # tuple column: list, not scalar tuple
        feats["station_label"] = station_label(key)
        feats = feats.dropna()
        feats_list.append(feats)
        whth_list.append(whth_2h.reindex(feats.index))

    feats_df = pd.concat(feats_list)
    whth_ref = pd.concat(whth_list)

    blocks = []
    pos = 0
    for key, sub in feats_df.groupby("station_key", sort=False):
        blocks.append((pos, pos + len(sub), station_label(key)))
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
    c = float(whth_pred); v = 0
    if c < 0: c = 0.0; v += 1
    if peak_period and peak_period > 0.5:
        mx = (1.0/7.0) * G * peak_period**2 / (2*np.pi)
        if c > mx: c = mx; v += 1
    if depth and depth > 0:
        if c > 0.78 * depth: c = 0.78 * depth; v += 1
    if whth_current is not None and abs(c - whth_current) > 1.5:
        c = whth_current + np.sign(c - whth_current) * 1.5; v += 1
    return c, v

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
        # explicit window start positions (station-aware windows)
        self.X=X; self.y=y; self.L=L; self.H=H; self.valid=valid
    def __len__(self):
        return len(self.valid) if self.valid is not None else max(0, len(self.X)-self.L-self.H+1)
    def __getitem__(self, i):
        s = self.valid[i] if self.valid is not None else i
        return (torch.tensor(self.X[s:s+self.L], dtype=torch.float32),
                torch.tensor(self.y[s+self.L+self.H-1], dtype=torch.float32))

def valid_window_starts(blocks, a, b, L=SEQ_LEN, H=STEPS_AHEAD):
    """All window start indices s with a <= s and s+L+H-1 <= b-1 (target row
    inside the split range) AND rows s..s+L+H-1 entirely inside one station
    block. Windows never span station boundaries."""
    starts = []
    for bs, be, _ in blocks:
        lo = max(a, bs)
        hi = min(b, be) - L - H + 1
        if hi > lo:
            starts.extend(range(lo, hi))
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
              tr_starts=None, va_starts=None, te_starts=None):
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

    best_val = float("inf"); pat = 0; hist = {"train":[], "val":[]}
    ckpt_path = os.path.join(out_dir, "fpt_epoch.pt")
    best_path = os.path.join(out_dir, "fpt_best.pt")

    for ep in range(EP):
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

        improved = v_l < best_val
        if improved: best_val = v_l; pat = 0; torch.save(model.state_dict(), best_path)
        else: pat += 1

        ckpt = {"epoch": ep, "model": model.state_dict(), "optimizer": optim.state_dict(),
                "scheduler": sched.state_dict(), "best_val": best_val}
        torch.save(ckpt, ckpt_path)

        if (ep+1) % 10 == 0 or ep == 0:
            log._log(f"FPT Ep {ep+1:3d} Tr {tr_l:.6f} Val {v_l:.6f} RMSE {math.sqrt(v_l):.4f} {'*BEST*' if improved else ''}")
        if pat >= PAT: log._log(f"FPT early stop @{ep+1}"); break
        clear_memory()

    model.load_state_dict(torch.load(best_path, weights_only=True)); model.eval()
    preds, acts = [], []
    with torch.no_grad():
        for x, y in te_ldr: preds.extend(model(x.to(device)).cpu().numpy()); acts.extend(y.numpy())
    preds = np.array(preds); acts = np.array(acts)

    # Physics correction with raw peak period/depth per window (Stokes/McCowan)
    preds_c = []; n_viol = 0
    for i, p in enumerate(preds):
        pc, v = physics_correct(p,
                                peak_period=(te_meta["wppe"][i] if te_meta["wppe"] is not None else None),
                                depth=(te_meta["depth"][i] if te_meta["depth"] is not None else None),
                                whth_current=te_meta["whth_current"][i])
        preds_c.append(pc); n_viol += v
    preds_c = np.array(preds_c)

    rmse = np.sqrt(mean_squared_error(acts, preds_c)); r2 = r2_score(acts, preds_c)
    per_station = _per_station_metrics(te_meta["station"], acts, preds_c)
    log._log(f"FPT: RMSE={rmse:.4f}m R2={r2:.4f} ({n_viol} physics corrections / {len(preds)} windows)")
    clear_memory()
    return rmse, r2, hist, per_station

# =============================================================================
# MODEL: Gradient Boosting
# =============================================================================

def train_gbr(X_train_s, y_train, X_test_s, y_test, feat_cols, out_dir, log, te_meta=None):
    param_dist = {"n_estimators":[300,500,700],"max_depth":[4,5,7],
                  "learning_rate":[0.01,0.03,0.05],"subsample":[0.7,0.8,1.0],"min_samples_leaf":[5,10,20]}
    gbr_base = GradientBoostingRegressor(random_state=42)
    search = RandomizedSearchCV(gbr_base, param_dist, n_iter=15, cv=3,
                                 scoring="neg_root_mean_squared_error", n_jobs=-1, random_state=42)
    search.fit(X_train_s, y_train)
    log._log(f"GBR best: {search.best_params_}")

    gbr = search.best_estimator_
    joblib.dump(gbr, os.path.join(out_dir, "gbr_model.pkl"))
    log._log(f"GBR model saved: {os.path.join(out_dir, 'gbr_model.pkl')}")

    preds = gbr.predict(X_test_s)
    # Physics correction per row (GBR predicts per row, not per window)
    preds_c = []; n_viol = 0
    for i, p in enumerate(preds):
        pc, v = physics_correct(p,
                                peak_period=(te_meta["wppe"][i] if te_meta is not None and te_meta["wppe"] is not None else None),
                                depth=(te_meta["depth"][i] if te_meta is not None and te_meta["depth"] is not None else None),
                                whth_current=(te_meta["whth_current"][i] if te_meta is not None else y_test[max(0, i-1)]))
        preds_c.append(pc); n_viol += v
    preds_c = np.array(preds_c)
    rmse = np.sqrt(mean_squared_error(y_test, preds_c)); r2 = r2_score(y_test, preds_c)
    per_station = _per_station_metrics(te_meta["station"], y_test, preds_c) if te_meta is not None else {}
    log._log(f"GBR: RMSE={rmse:.4f}m R2={r2:.4f} ({n_viol} physics corrections / {len(preds)} rows)")

    # Feature importance
    imp = pd.DataFrame({"feature": feat_cols, "importance": gbr.feature_importances_}).sort_values("importance", ascending=False)
    imp.to_csv(os.path.join(out_dir, "feature_importance.csv"), index=False)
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
                tr_starts=None, va_starts=None, te_starts=None):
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
                torch.save({"epoch": ep, "model": _trainable_sd(pllama), "best_val": best_v2}, best_path)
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

        # Physics correction with raw peak period/depth per window (Stokes/McCowan)
        preds2_c=[]; n_viol=0
        for i,p in enumerate(preds2):
            pc,v=physics_correct(p,
                                 peak_period=(te_meta["wppe"][i] if te_meta["wppe"] is not None else None),
                                 depth=(te_meta["depth"][i] if te_meta["depth"] is not None else None),
                                 whth_current=te_meta["whth_current"][i])
            preds2_c.append(pc); n_viol+=v
        preds2_c=np.array(preds2_c)
        rmse=np.sqrt(mean_squared_error(acts2,preds2_c)); r2=r2_score(acts2,preds2_c)
        per_station = _per_station_metrics(te_meta["station"], acts2, preds2_c)
        log._log(f"LLAMA: RMSE={rmse:.4f}m R2={r2:.4f} ({n_viol} physics corrections / {len(preds2)} windows)")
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

    df = load_and_impute(args.input, LOG, station_filter=args.station)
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

    scaler = joblib.load(scaler_path)
    if getattr(scaler, "n_features_in_", n_feat) != n_feat:
        LOG._log(f"FATAL: scaler expects {scaler.n_features_in_} features but feature_cols.json has {n_feat}")
        sys.exit(1)

    X_all = feats_df[feat_cols].values.astype(np.float32)
    X_s = scaler.transform(X_all)
    y_placeholder = feats_df["WHTH_target"].values.astype(np.float32)

    starts = valid_window_starts(blocks, 0, len(X_all))
    if len(starts) == 0:
        LOG._log("FATAL: no valid prediction windows (data too short?)")
        sys.exit(1)
    te_meta = build_te_meta(feats_df, whth_ref, starts + SEQ_LEN - 1, starts + SEQ_LEN)
    LOG._log(f"Predict: {len(starts):,} windows across {len(blocks)} station block(s) "
             f"(rows not in any window act as context/warm-up only)")

    if args.model == "gbr":
        gbr = joblib.load(model_files["gbr"])
        raw = gbr.predict(X_s[starts + SEQ_LEN - 1]).astype(float)
    elif args.model == "fpt":
        model = FastPatchTransformer(n_feat).to(device)
        model.load_state_dict(torch.load(model_files["fpt"], weights_only=True))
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

    preds_c = []; n_viol = []
    for i, p in enumerate(raw):
        pc, v = physics_correct(float(p),
                                peak_period=(te_meta["wppe"][i] if te_meta["wppe"] is not None else None),
                                depth=(te_meta["depth"][i] if te_meta["depth"] is not None else None),
                                whth_current=float(te_meta["whth_current"][i]))
        preds_c.append(pc); n_viol.append(v)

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
                        help="optional single-station filter: 'LAT LON [DEPTH]' (e.g. '-19.3 147.62 28')")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--llama_batch_size", type=int, default=4)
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

    if args.mode == "predict":
        run_predict(args, LOG, ckpt_dir, device)
        return

    # 1. Load & impute
    df = load_and_impute(args.input, LOG, station_filter=args.station)

    # 2. Feature engineering
    feats_df, feat_cols, whth_ref, blocks = engineer_features(df, LOG)

    # 3. Split
    N = len(feats_df)
    s80, s90 = int(0.80*N), int(0.90*N)
    X_all = feats_df[feat_cols].values.astype(np.float32)
    y_all = feats_df["WHTH_target"].values.astype(np.float32)
    X_train, y_train = X_all[:s80], y_all[:s80]
    X_val,   y_val   = X_all[s80+BUFFER:s90], y_all[s80+BUFFER:s90]
    X_test,  y_test  = X_all[s90+BUFFER:], y_all[s90+BUFFER:]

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

    # Station-aware window starts (local to each split slice)
    tr_starts = valid_window_starts(blocks, 0, s80)
    va_starts = valid_window_starts(blocks, s80+BUFFER, s90) - (s80+BUFFER)
    te_starts_g = valid_window_starts(blocks, s90+BUFFER, N)
    te_starts = te_starts_g - (s90+BUFFER)
    if len(tr_starts) == 0 or len(va_starts) == 0 or len(te_starts) == 0:
        LOG._log(f"FATAL: no valid windows in a split (train={len(tr_starts)} "
                 f"val={len(va_starts)} test={len(te_starts)}) — data too short?")
        sys.exit(1)
    LOG._log(f"Windows: train={len(tr_starts):,} val={len(va_starts):,} test={len(te_starts):,}")

    # Physics/eval metadata (windows for FPT/Llama, rows for GBR)
    te_meta_win  = build_te_meta(feats_df, whth_ref, te_starts_g + SEQ_LEN - 1, te_starts_g + SEQ_LEN)
    row_pos = np.arange(s90+BUFFER, N)
    te_meta_rows = build_te_meta(feats_df, whth_ref, row_pos, row_pos)

    # Persistence baseline (per-window, station-aware)
    pp = y_all[te_starts_g + SEQ_LEN - 1]
    aa = y_all[te_starts_g + SEQ_LEN]
    rmse_p = np.sqrt(mean_squared_error(aa, pp)); r2_p = r2_score(aa, pp)
    LOG._log(f"Persistence: RMSE={rmse_p:.4f}m R2={r2_p:.4f}")
    per_station_p = _per_station_metrics(te_meta_win["station"], aa, pp)

    results = {"Persistence": (rmse_p, r2_p)}
    per_station = {lab: {"Persistence": v} for lab, v in per_station_p.items()}

    # 4. Train models
    if args.model in ("all", "fpt"):
        rmse, r2, hist, ps = train_fpt(X_train_s, y_train, X_val_s, y_val, X_test_s, y_test,
                                       device, ckpt_dir, LOG, te_meta_win,
                                       epochs=args.epochs, batch_size=args.batch_size,
                                       tr_starts=tr_starts, va_starts=va_starts, te_starts=te_starts)
        results["FastPatchTransformer"] = (rmse, r2)
        for lab, v in ps.items(): per_station.setdefault(lab, {})["FastPatchTransformer"] = v

    if args.model in ("all", "gbr"):
        rmse, r2, ps = train_gbr(X_train_s, y_train, X_test_s, y_test, feat_cols,
                                 ckpt_dir, LOG, te_meta_rows)
        results["GradientBoosting"] = (rmse, r2)
        for lab, v in ps.items(): per_station.setdefault(lab, {})["GradientBoosting"] = v

    if args.model in ("all", "llama"):
        rmse, r2, ps = train_llama(X_train_s, y_train, X_val_s, y_val, X_test_s, y_test,
                                   device, ckpt_dir, args.hf_token, LOG, te_meta_win,
                                   epochs=args.epochs, batch_size=args.llama_batch_size,
                                   tr_starts=tr_starts, va_starts=va_starts, te_starts=te_starts)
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
    }
    with open(os.path.join(args.output, "results.json"), "w") as f:
        json.dump(out_results, f, indent=2)
    LOG._log(f"Results saved: {os.path.join(args.output, 'results.json')}")
    LOG._log(f"Total session: {LOG.elapsed()}")
    LOG._log("PIPELINE COMPLETE")

if __name__ == "__main__":
    main()
