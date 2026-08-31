#!/usr/bin/env python3
"""
================================================================================
STEP 2: WHTH Prediction Modeling
================================================================================

Build and evaluate multiple models for predicting significant wave height
(WHTH) from available wave parameters. Uses rigorous time-series split.

Models:
  1. Persistence baseline   (WHTH_t = WHTH_{t-1})
  2. Linear Regression       (sklearn)
  3. Gradient Boosting       (sklearn)
  4. LSTM                    (PyTorch)
  5. Temporal Transformer    (PyTorch)

Outputs:
  - prediction_results.csv   Per-model metrics
  - figures_step2/           Evaluation plots
  - models/whth_lstm.pt, models/whth_transformer.pt

Usage:
  python step2_whth_prediction.py

Requirements:
  pandas, numpy, matplotlib, seaborn, scipy, torch, scikit-learn
================================================================================
"""

import os, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from scipy import stats as sp_stats

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
warnings.filterwarnings("ignore")
np.random.seed(42)
torch.manual_seed(42)
sns.set_theme(style="whitegrid", palette="muted")

DATA_PATH    = "IMOS_-_National_Mooring_Network_-_Wave_time-series(1).csv"
CLEANED_PATH = "cleaned_data.csv"
MODEL_DIR    = Path("models")
FIG_DIR      = Path("figures_step2")
MODEL_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

# Time-series split
TRAIN_END = "2023-06-30"
VAL_END   = "2024-06-30"

# Sequence params for neural models
SEQ_LEN   = 48         # 4 days at 2h
PRED_HORIZONS = [1, 3, 6]  # predict 2h, 6h, 12h ahead

# Training
BATCH_SIZE   = 64
EPOCHS       = 80
LR           = 3e-4
WEIGHT_DECAY = 1e-4
PATIENCE     = 15

DEVICE = torch.device("cpu")
print(f"Device: {DEVICE}")

# =============================================================================
# 1. DATA LOADING & FEATURE ENGINEERING
# =============================================================================
print("\n" + "=" * 70)
print("[1/6] Loading data & engineering features")
print("=" * 70)

# Load cleaned data if available, otherwise original
if Path(CLEANED_PATH).exists():
    print(f"Loading cleaned data from {CLEANED_PATH}")
    df = pd.read_csv(CLEANED_PATH, low_memory=False, na_values=[""])
    if "TIME" in df.columns:
        df["TIME"] = pd.to_datetime(df["TIME"], errors="coerce")
        df = df.set_index("TIME").sort_index()
else:
    print(f"Loading original data (run step1 first for anomaly flags)")
    df_raw = pd.read_csv(DATA_PATH, low_memory=False, na_values=[""])
    df_raw["TIME"] = pd.to_datetime(df_raw["TIME"], errors="coerce")
    df = df_raw.set_index("TIME").sort_index()

# Use only QC=0/1 records for training
good_mask = df["WHTH_quality_control"].isin([0, 1]) if "WHTH_quality_control" in df.columns else pd.Series(True, index=df.index)
good_mask &= df["WHTH"].notna()
df_good = df[good_mask].copy()
print(f"Good records: {len(df_good)} / {len(df)}")

# ---- Feature Engineering ----
print("Engineering features...")

# Base wave variables (from EDA: exclude near-redundant WHTE, WMSH r>0.98)
# NOTE: These are "concurrent" measurements — known at time t along with WHTH(t).
# For a FORECASTING setup, we use concurrent vars at time t to predict WHTH at time t+1
# (i.e., 2 hours ahead). This is realistic: we observe all sensors, then predict next step.

base_vars = [
    "WWSH", "SWSH",                           # wind/swell heights
    "WPPE", "WWPP", "SWPP",                   # periods
    "WPTH", "WPMH", "WPTE",                    # more periods
    "DEPTH",                                    # water depth
]

# Direction sin/cos transforms
dir_vars = ["WPDI", "WWPD", "SWPD"]
for dv in dir_vars:
    if dv in df_good.columns:
        rad = np.deg2rad(df_good[dv].fillna(0))
        df_good[f"{dv}_sin"] = np.sin(rad)
        df_good[f"{dv}_cos"] = np.cos(rad)
        base_vars.extend([f"{dv}_sin", f"{dv}_cos"])

# Temporal features
df_good["hour_sin"] = np.sin(2 * np.pi * df_good.index.hour / 24)
df_good["hour_cos"] = np.cos(2 * np.pi * df_good.index.hour / 24)
df_good["doy_sin"]  = np.sin(2 * np.pi * df_good.index.dayofyear / 365.25)
df_good["doy_cos"]  = np.cos(2 * np.pi * df_good.index.dayofyear / 365.25)
base_vars.extend(["hour_sin", "hour_cos", "doy_sin", "doy_cos"])

# Anomaly flag from Step 1 (if available)
if "anomaly_flag" in df_good.columns:
    base_vars.append("anomaly_flag")

# Resample to 2h
whth_2h = df_good["WHTH"].resample("2h").mean()
features_2h = df_good[base_vars].resample("2h").mean()

# --- FORECAST SETUP ---
# Features at time t predict WHTH at time t+1 (2 hours ahead).
# All rolling/lag features use ONLY data available at time t (shift before compute).

# Lagged WHTH features: shift(1) = WHTH at previous timestep (t-2h)
for lag in [1, 2, 3, 6, 12, 24]:
    features_2h[f"WHTH_lag{lag}"] = whth_2h.shift(lag)

# Rolling statistics computed on PAST data only:
# shift(1) excludes current value, then compute rolling window
whth_past = whth_2h.shift(1)
features_2h["WHTH_roll_mean_6h"] = whth_past.rolling(3, min_periods=1).mean()
features_2h["WHTH_roll_std_12h"] = whth_past.rolling(6, min_periods=1).std()
features_2h["WHTH_roll_max_24h"] = whth_past.rolling(12, min_periods=1).max()

# Target: WHTH at NEXT timestep (t+1, i.e., 2h ahead forecast)
features_2h["WHTH_target"] = whth_2h.shift(-1)

# Drop rows with NaN in critical features or target
features_2h = features_2h.dropna()

# Collect all feature names
feature_cols = [c for c in features_2h.columns if c != "WHTH_target"]
target_col   = "WHTH_target"

print(f"Features: {len(feature_cols)}")
print(f"  Base wave vars: WWSH, SWSH, WPPE, WWPP, SWPP, WPTH, WPMH, WPTE, DEPTH")
print(f"  Direction sin/cos: 6 features")
print(f"  Temporal: hour_sin, hour_cos, doy_sin, doy_cos")
print(f"  Lagged WHTH: t-1 through t-24 (6 lags)")
print(f"  Rolling: mean_6h, std_12h, max_24h  (all computed on PAST data)")
print(f"  Target: WHTH at t+1 (2-hour-ahead forecast)")
print(f"Total records: {len(features_2h):,}")


# =============================================================================
# 2. TRAIN/VAL/TEST SPLIT
# =============================================================================
print("\n" + "=" * 70)
print("[2/6] Time-ordered train/val/test split")
print("=" * 70)

def time_split(df, train_end, val_end):
    train = df[df.index <= train_end].copy()
    val   = df[(df.index > train_end) & (df.index <= val_end)].copy()
    test  = df[df.index > val_end].copy()
    return train, val, test

train_df, val_df, test_df = time_split(features_2h, TRAIN_END, VAL_END)

print(f"Train: {len(train_df):,} records ({train_df.index.min().date()} to {train_df.index.max().date()})")
print(f"Val:   {len(val_df):,} records ({val_df.index.min().date()} to {val_df.index.max().date()})")
print(f"Test:  {len(test_df):,} records ({test_df.index.min().date()} to {test_df.index.max().date()})")

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(train_df[feature_cols].values)
X_val   = scaler.transform(val_df[feature_cols].values)
X_test  = scaler.transform(test_df[feature_cols].values)

y_train = train_df[target_col].values
y_val   = val_df[target_col].values
y_test  = test_df[target_col].values

print(f"Feature matrix: {X_train.shape[1]} features")


# =============================================================================
# 3. BASELINE & SKLEARN MODELS
# =============================================================================
print("\n" + "=" * 70)
print("[3/6] Training baseline & sklearn models")
print("=" * 70)

results = {}

# --- 3a. Persistence baseline ---
print("\n-- Persistence baseline: WHTH(t+1) = WHTH(t) --")
# WHTH_lag1 is WHTH at t (since target is at t+1, lag1 = current value)
persist_preds = test_df["WHTH_lag1"].values
rmse_p = np.sqrt(mean_squared_error(y_test, persist_preds))
mae_p  = mean_absolute_error(y_test, persist_preds)
r2_p   = r2_score(y_test, persist_preds)
results["Persistence"] = {"RMSE": rmse_p, "MAE": mae_p, "R2": r2_p}
print(f"  RMSE={rmse_p:.4f} m, MAE={mae_p:.4f} m, R2={r2_p:.4f}")

# --- 3b. Linear Regression ---
print("\n-- Linear Regression --")
lr = LinearRegression()
lr.fit(X_train, y_train)
lr_preds = lr.predict(X_test)
rmse_lr = np.sqrt(mean_squared_error(y_test, lr_preds))
mae_lr  = mean_absolute_error(y_test, lr_preds)
r2_lr   = r2_score(y_test, lr_preds)
results["Linear Reg."] = {"RMSE": rmse_lr, "MAE": mae_lr, "R2": r2_lr}
print(f"  RMSE={rmse_lr:.4f} m, MAE={mae_lr:.4f} m, R2={r2_lr:.4f}")

# --- 3c. Gradient Boosting ---
print("\n-- Gradient Boosting Regressor --")
gbr = GradientBoostingRegressor(
    n_estimators=300, max_depth=5, learning_rate=0.05,
    subsample=0.8, min_samples_leaf=10, random_state=42,
)
gbr.fit(X_train, y_train)
gbr_preds = gbr.predict(X_test)
rmse_gbr = np.sqrt(mean_squared_error(y_test, gbr_preds))
mae_gbr  = mean_absolute_error(y_test, gbr_preds)
r2_gbr   = r2_score(y_test, gbr_preds)
results["Grad. Boost"] = {"RMSE": rmse_gbr, "MAE": mae_gbr, "R2": r2_gbr}
print(f"  RMSE={rmse_gbr:.4f} m, MAE={mae_gbr:.4f} m, R2={r2_gbr:.4f}")

# Feature importance
feature_imp = pd.DataFrame({
    "feature": feature_cols,
    "importance": gbr.feature_importances_,
}).sort_values("importance", ascending=False)
print("\nTop 10 features (Gradient Boosting):")
for _, row in feature_imp.head(10).iterrows():
    print(f"  {row['feature']:30s} {row['importance']:.4f}")


# =============================================================================
# 4. NEURAL DATASET
# =============================================================================
print("\n" + "=" * 70)
print("[4/6] Building sequence datasets for neural models")
print("=" * 70)

class WaveSequenceDataset(Dataset):
    """Build (sequence, target) pairs from time-ordered data."""

    def __init__(self, features, targets, seq_len=SEQ_LEN, horizon=1):
        """
        features: (N, D) numpy array
        targets:  (N,) numpy array
        horizon:  steps ahead to predict (1=2h, 3=6h, 6=12h)
        """
        self.seq_len = seq_len
        self.horizon = horizon
        self.samples = []

        for i in range(len(features) - seq_len - horizon + 1):
            seq_x = torch.tensor(features[i:i+seq_len], dtype=torch.float32)
            seq_y = torch.tensor(targets[i+seq_len+horizon-1], dtype=torch.float32)
            self.samples.append((seq_x, seq_y))

        # Also add target at last known position for auxiliary loss
        # (simplifies training: predict WHTH from sequence)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]

# Use horizon=1 (2h prediction) for primary training
train_ds = WaveSequenceDataset(X_train, y_train, horizon=1)
val_ds   = WaveSequenceDataset(X_val, y_val, horizon=1)
test_ds  = WaveSequenceDataset(X_test, y_test, horizon=1)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
test_loader  = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

print(f"Train sequences: {len(train_ds):,} | Val: {len(val_ds):,} | Test: {len(test_ds):,}")
print(f"Input shape: (batch, {SEQ_LEN}, {X_train.shape[1]})")


# =============================================================================
# 5. NEURAL MODELS
# =============================================================================
print("\n" + "=" * 70)
print("[5/6] Training neural models")
print("=" * 70)

N_FEATURES = X_train.shape[1]

# --- 5a. LSTM ---
class WavePredictLSTM(nn.Module):
    def __init__(self, n_features=N_FEATURES, hidden=128, layers=2, dropout=0.2):
        super().__init__()
        self.proj   = nn.Linear(n_features, hidden)
        self.lstm   = nn.LSTM(hidden, hidden, layers, batch_first=True, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.head   = nn.Linear(hidden, 1)

    def forward(self, x):
        # x: (batch, seq_len, n_features)
        batch, seq, _ = x.shape
        emb = self.dropout(torch.relu(self.proj(x)))
        out, _ = self.lstm(emb)
        # Use last timestep output for prediction
        return self.head(out[:, -1, :]).squeeze(-1)

def train_model(model, train_ldr, val_ldr, name, epochs=EPOCHS):
    model = model.to(DEVICE)
    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=LR/100)
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    pat = 0
    history = {"train": [], "val": []}

    for ep in range(epochs):
        model.train()
        tr_loss = 0.0
        for x, y in train_ldr:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            pred = model(x)
            loss = criterion(pred, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_loss += loss.item()
        tr_loss /= len(train_ldr)
        history["train"].append(tr_loss)

        model.eval()
        v_loss = 0.0
        with torch.no_grad():
            for x, y in val_ldr:
                x, y = x.to(DEVICE), y.to(DEVICE)
                v_loss += criterion(model(x), y).item()
        v_loss /= len(val_ldr)
        history["val"].append(v_loss)

        scheduler.step()

        if v_loss < best_val_loss:
            best_val_loss = v_loss
            pat = 0
            torch.save(model.state_dict(), MODEL_DIR / f"whth_{name}.pt")
        else:
            pat += 1
            if pat >= PATIENCE:
                break

    model.load_state_dict(torch.load(MODEL_DIR / f"whth_{name}.pt", weights_only=True))
    print(f"  {name}: best val MSE={best_val_loss:.6f} (RMSE={np.sqrt(best_val_loss):.4f} m)")
    return model, history

# Train LSTM
print("\n-- LSTM --")
lstm_model = WavePredictLSTM()
n_lstm = sum(p.numel() for p in lstm_model.parameters())
print(f"  Parameters: {n_lstm:,}")

lstm_model, lstm_hist = train_model(lstm_model, train_loader, val_loader, "lstm")

# Evaluate
lstm_model.eval()
lstm_preds = []
lstm_actuals = []
with torch.no_grad():
    for x, y in test_loader:
        pred = lstm_model(x.to(DEVICE))
        lstm_preds.extend(pred.cpu().numpy())
        lstm_actuals.extend(y.numpy())
lstm_preds = np.array(lstm_preds)
lstm_actuals = np.array(lstm_actuals)

rmse_lstm = np.sqrt(mean_squared_error(lstm_actuals, lstm_preds))
mae_lstm  = mean_absolute_error(lstm_actuals, lstm_preds)
r2_lstm   = r2_score(lstm_actuals, lstm_preds)
results["LSTM"] = {"RMSE": rmse_lstm, "MAE": mae_lstm, "R2": r2_lstm}
print(f"  Test:  RMSE={rmse_lstm:.4f} m, MAE={mae_lstm:.4f} m, R2={r2_lstm:.4f}")


# --- 5b. Temporal Transformer ---
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=200):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[:x.size(1)].unsqueeze(0)

class WaveTransformer(nn.Module):
    def __init__(self, n_features=N_FEATURES, d_model=128, n_heads=4,
                 n_layers=3, dropout=0.2):
        super().__init__()
        self.proj = nn.Linear(n_features, d_model)
        self.pos_enc = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model*4,
            dropout=dropout, batch_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):
        emb = self.dropout(torch.relu(self.proj(x)))
        emb = self.pos_enc(emb)
        out = self.encoder(emb)
        # Pool over time dimension (mean of last few positions)
        pooled = out[:, -8:, :].mean(dim=1)  # last 8 steps = 16h
        return self.head(pooled).squeeze(-1)

# Train Transformer
print("\n-- Temporal Transformer --")
transformer = WaveTransformer()
n_trans = sum(p.numel() for p in transformer.parameters())
print(f"  Parameters: {n_trans:,}")

transformer, trans_hist = train_model(transformer, train_loader, val_loader, "transformer")

# Evaluate
transformer.eval()
trans_preds = []
trans_actuals = []
with torch.no_grad():
    for x, y in test_loader:
        pred = transformer(x.to(DEVICE))
        trans_preds.extend(pred.cpu().numpy())
        trans_actuals.extend(y.numpy())
trans_preds = np.array(trans_preds)
trans_actuals = np.array(trans_actuals)

rmse_trans = np.sqrt(mean_squared_error(trans_actuals, trans_preds))
mae_trans  = mean_absolute_error(trans_actuals, trans_preds)
r2_trans   = r2_score(trans_actuals, trans_preds)
results["Transformer"] = {"RMSE": rmse_trans, "MAE": mae_trans, "R2": r2_trans}
print(f"  Test:  RMSE={rmse_trans:.4f} m, MAE={mae_trans:.4f} m, R2={r2_trans:.4f}")


# =============================================================================
# 6. EVALUATION & VISUALIZATION
# =============================================================================
print("\n" + "=" * 70)
print("[6/6] Evaluation & visualization")
print("=" * 70)

# --- Results table ---
results_df = pd.DataFrame(results).T
results_df.index.name = "Model"
results_df = results_df.round(4)
results_df = results_df.sort_values("RMSE")

print("\n--- Model Comparison (Test Set) ---")
print(results_df.to_string())
results_df.to_csv("prediction_results.csv")
print("\nSaved prediction_results.csv")

# --- Training curves ---
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(lstm_hist["train"], label="Train", color="steelblue")
axes[0].plot(lstm_hist["val"], label="Val", color="darkorange")
axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("MSE")
axes[0].set_title("LSTM Training Curve"); axes[0].legend(); axes[0].grid(True, alpha=0.3)
axes[1].plot(trans_hist["train"], label="Train", color="steelblue")
axes[1].plot(trans_hist["val"], label="Val", color="darkorange")
axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("MSE")
axes[1].set_title("Transformer Training Curve"); axes[1].legend(); axes[1].grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig(FIG_DIR / "s2_training_curves.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# --- Scatter: Predicted vs Actual ---
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.flatten()

pred_dict = {
    "Persistence": persist_preds,
    "Linear Reg.": lr_preds,
    "Grad. Boost": gbr_preds,
    "LSTM": lstm_preds,
    "Transformer": trans_preds,
}

# Align test set: sklearn models predict on all test records, neural on sequences
n_seq = min(len(t) for t in [lstm_actuals, trans_actuals])
n_sklearn = min(len(persist_preds), len(lr_preds), len(gbr_preds))

for i, (name, preds) in enumerate(pred_dict.items()):
    ax = axes[i]
    if name in ["LSTM", "Transformer"]:
        actual = lstm_actuals[:n_seq] if name == "LSTM" else trans_actuals[:n_seq]
        pred   = preds[:n_seq]
    else:
        actual = y_test[:n_sklearn]
        pred   = preds[:n_sklearn]

    ax.scatter(actual, pred, s=3, alpha=0.3, color="steelblue", edgecolor="none")
    lims = [min(actual.min(), pred.min()), max(actual.max(), pred.max())]
    ax.plot(lims, lims, "r--", linewidth=1.5, label="Perfect")
    ax.set_xlabel("Actual WHTH (m)"); ax.set_ylabel("Predicted WHTH (m)")
    r = results_df.loc[name, "R2"] if name in results_df.index else np.nan
    rmse = results_df.loc[name, "RMSE"] if name in results_df.index else np.nan
    ax.set_title(f"{name}  (R2={r:.3f}, RMSE={rmse:.3f} m)")
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

axes[-1].set_visible(False)
plt.tight_layout()
fig.savefig(FIG_DIR / "s2_pred_scatter.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# --- Time series: best model vs actual ---
best_model = results_df.index[0]  # lowest RMSE
print(f"\nBest model: {best_model}")

fig, ax = plt.subplots(figsize=(14, 5))
# Use test set dates for sequence models
test_times_seq = test_df.index[SEQ_LEN:SEQ_LEN+len(lstm_actuals)]

# Plot sklearn predictions (all test records)
test_times_sk = test_df.index[:n_sklearn]
ax.plot(test_times_sk, y_test[:n_sklearn], linewidth=0.8, color="black",
        alpha=0.8, label="Actual WHTH")
ax.plot(test_times_sk, gbr_preds[:n_sklearn], linewidth=0.6, color="steelblue",
        alpha=0.7, label=f"Grad. Boost (R2={r2_gbr:.3f})")

# Pick a zoomed month for detail
ax.set_xlabel("Time"); ax.set_ylabel("WHTH (m)")
ax.set_title(f"WHTH Prediction — Test Set ({best_model} is best model)")
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig(FIG_DIR / "s2_pred_timeseries.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# --- Feature importance (Gradient Boosting) ---
fig, ax = plt.subplots(figsize=(10, 8))
top20 = feature_imp.head(20).iloc[::-1]
ax.barh(range(len(top20)), top20["importance"].values, color="steelblue", edgecolor="white")
ax.set_yticks(range(len(top20)))
ax.set_yticklabels(top20["feature"].values, fontsize=8)
ax.set_xlabel("Feature Importance (Gini)")
ax.set_title("Top 20 Feature Importances — Gradient Boosting")
ax.grid(axis="x", alpha=0.3)
plt.tight_layout()
fig.savefig(FIG_DIR / "s2_feature_importance.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# --- Residuals ---
fig, axes = plt.subplots(2, 2, figsize=(14, 8))
for ax, (name, preds) in zip(axes.flatten(),
                              [("Grad. Boost", gbr_preds[:n_sklearn]),
                               ("LSTM", lstm_preds[:n_seq]),
                               ("Transformer", trans_preds[:n_seq]),
                               ("Linear Reg.", lr_preds[:n_sklearn])]):
    actual = y_test[:len(preds)]
    residuals = actual - preds
    ax.hist(residuals, bins=60, color="steelblue", edgecolor="white", alpha=0.85, density=True)
    # Overlay normal fit
    mu, sigma = residuals.mean(), residuals.std()
    xr = np.linspace(residuals.min(), residuals.max(), 200)
    ax.plot(xr, sp_stats.norm.pdf(xr, mu, sigma), color="red", linewidth=2,
            linestyle="--", label=f"N({mu:.3f},{sigma:.3f})")
    ax.axvline(0, color="black", linewidth=1, linestyle="-", alpha=0.5)
    ax.set_xlabel("Residual (Actual - Predicted) [m]")
    ax.set_ylabel("Density")
    ax.set_title(f"{name} Residuals")
    ax.legend(fontsize=7); ax.grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig(FIG_DIR / "s2_residuals.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# --- Model comparison bar chart ---
fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
metrics = ["RMSE", "MAE", "R2"]
for ax, metric in zip(axes, metrics):
    vals = results_df[metric]
    colors = ["#2c7bb6"] * len(vals)
    if metric == "R2":
        colors[vals.argmax()] = "#d7191c"  # highlight best
    else:
        colors[vals.argmin()] = "#d7191c"
    bars = ax.bar(vals.index, vals.values, color=colors, edgecolor="white", alpha=0.85)
    ax.set_title(f"{metric} Comparison")
    ax.set_ylabel(metric)
    ax.tick_params(axis="x", rotation=30, labelsize=8)
    # Add value labels
    for bar, val in zip(bars, vals.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                f"{val:.4f}", ha="center", fontsize=7, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
fig.savefig(FIG_DIR / "s2_model_comparison.png", dpi=200, bbox_inches="tight")
plt.close(fig)

print("All figures saved to figures_step2/")

# --- Summary ---
print("\n" + "=" * 70)
print("STEP 2 — SUMMARY")
print("=" * 70)
print(f"""
  Features:     {N_FEATURES} engineered features
  Split:        Train (to {TRAIN_END}), Val (to {VAL_END}), Test (to 2025-08)
  Samples:      Train={len(train_ds):,} seq, Val={len(val_ds):,} seq, Test={len(test_ds):,} seq

  Model Comparison (Test Set):
{results_df.to_string()}

  Best model:   {best_model}

  Outputs:
    prediction_results.csv
    models/whth_lstm.pt, models/whth_transformer.pt
    figures_step2/
""")
print("STEP 2 COMPLETE.")
print("\nALL DONE. Both steps complete.")
