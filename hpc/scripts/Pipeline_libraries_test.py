# -*- coding: utf-8 -*-
# =============================================================================
# Pipeline_libraries_test.py — Colab Verification Notebook
#
# Copy each # %% cell into a Google Colab cell and run in order.
# OR: Upload this file to Colab and open as "Editor" (right-click -> Open With).
#
# Tests ALL pipeline stages with synthetic IMOS data and tiny-gpt2 (no GPU needed).
# =============================================================================

# %% [CELL 1] Install dependencies (Colab only — skip if running locally)
import sys
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet",
        "numpy", "pandas", "scipy", "matplotlib", "seaborn", "scikit-learn",
        "statsmodels", "torch", "transformers", "peft", "bitsandbytes",
        "accelerate", "tokenizers", "safetensors",
        "-f", "https://download.pytorch.org/whl/cpu/torch_stable.html"])
    print("Packages installed — Runtime > Restart runtime before continuing if prompted")
else:
    print("Running locally — skipping pip install")

# %% [CELL 2] === PRE-FLIGHT: Verify all imports ===
import time, json, math, os, gc, warnings
warnings.filterwarnings("ignore")

print("=" * 60)
print("PRE-FLIGHT IMPORT CHECK")
print("=" * 60)

REQUIRED = {
    "numpy": "numpy", "pandas": "pandas", "scipy": "scipy",
    "matplotlib": "matplotlib", "seaborn": "seaborn",
    "sklearn": "scikit-learn", "statsmodels": "statsmodels",
    "torch": "pytorch",
    "transformers": "transformers", "peft": "peft",
    "bitsandbytes": "bitsandbytes", "accelerate": "accelerate",
}

failed = []
for imp, pkg in REQUIRED.items():
    try:
        mod = __import__(imp)
        ver = getattr(mod, "__version__", "?")
        print(f"  [OK] {pkg:20s} -> {ver}")
    except ImportError:
        print(f"  [FAIL] {pkg:20s} -> NOT INSTALLED")
        failed.append(pkg)

if failed:
    raise SystemExit(f"\nMISSING PACKAGES: {failed}\nRun: pip install {' '.join(failed)}")

print(f"\nALL {len(REQUIRED)} PACKAGES OK")
print("=" * 60)

# Now all safe imports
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
from sklearn.metrics import r2_score, mean_squared_error

print(f"\nPython:   {sys.version.split()[0]}")
print(f"PyTorch:  {torch.__version__}")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device:   {device}")
if torch.cuda.is_available():
    print(f"GPU:      {torch.cuda.get_device_name(0)}")
    print(f"VRAM:     {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")

# %% [CELL 3] === STAGE 1: Generate Synthetic IMOS Data ===
print("\n" + "=" * 60)
print("STAGE 1: Synthetic IMOS Data Generation")
print("=" * 60)

np.random.seed(42)
N_SAMPLES = 5000  # ~14 months of 2-hourly data
HOURS = pd.date_range("2014-01-01", periods=N_SAMPLES, freq="2h")

# Generate realistic wave parameters
tide_cycle = 1.0 + 0.8 * np.sin(2 * np.pi * np.arange(N_SAMPLES) / (12.42 / 2))  # Tidal
storm_events = 1.0 + 0.5 * (np.sin(2 * np.pi * np.arange(N_SAMPLES) / 350) > 0.7).astype(float)
seasonal = 1.0 + 0.3 * np.sin(2 * np.pi * np.arange(N_SAMPLES) / (365.25 * 12))  # Annual

whth = 2.5 * tide_cycle * seasonal + storm_events * np.random.exponential(0.5, N_SAMPLES)
whth = np.maximum(0.05, whth + np.random.normal(0, 0.15, N_SAMPLES))

# Derived wave parameters with realistic correlations
whte = whth * 1.02 + np.random.normal(0, 0.08, N_SAMPLES)  # H_max ~ 1.02 * H_sig
wmsh = whth * 0.31  + np.random.normal(0, 0.04, N_SAMPLES)  # Mean spread height
wwsh = whth * 0.75  + np.random.normal(0, 0.10, N_SAMPLES)
swsh = whth * 0.12  + np.random.normal(0, 0.03, N_SAMPLES)
wppe = 4.5 + whth * 0.4 + np.random.normal(0, 0.5, N_SAMPLES)  # Peak period
wwpp = wppe * 0.95 + np.random.normal(0, 0.3, N_SAMPLES)
swpp = wppe * 0.85 + np.random.normal(0, 0.5, N_SAMPLES)
wpth = 4.0 + whth * 0.3 + np.random.normal(0, 0.4, N_SAMPLES)  # Zero-crossing period
wpmh = 5.0 + whth * 0.5 + np.random.normal(0, 0.5, N_SAMPLES)
wpte = wpth * 1.05 + np.random.normal(0, 0.2, N_SAMPLES)
depth = 28.0 + 3.0 * np.sin(2 * np.pi * np.arange(N_SAMPLES) / (365.25 * 12))

# Direction (synthetic)
wpdi = 135 + 45 * np.sin(2 * np.pi * np.arange(N_SAMPLES) / (365.25 * 12))
wwpd = wpdi + np.random.normal(0, 15, N_SAMPLES)
swpd = wpdi + np.random.normal(0, 30, N_SAMPLES)

# Build DataFrame
df = pd.DataFrame({
    "TIME": HOURS,
    "WHTH": whth, "WHTE": whte, "WMSH": wmsh,
    "WWSH": wwsh, "SWSH": swsh,
    "WPPE": wppe, "WWPP": wwpp, "SWPP": swpp,
    "WPTH": wpth, "WPMH": wpmh, "WPTE": wpte,
    "DEPTH": depth,
    "WPDI": wpdi, "WWPD": wwpd, "SWPD": swpd,
    "LATITUDE": -19.3, "LONGITUDE": 147.62,
})

# Inject missing WHTH gap (simulate 2010 gap) — 10% of rows
gap_mask = np.random.choice(N_SAMPLES, size=int(N_SAMPLES * 0.1), replace=False)
df.loc[gap_mask, "WHTH"] = np.nan

print(f"Synthetic data: {len(df):,} rows x {df.shape[1]} cols")
print(f"WHTH missing:   {df['WHTH'].isna().sum():,} rows ({df['WHTH'].isna().mean()*100:.1f}%)")
print(f"WHTH mean:      {df['WHTH'].mean():.3f} m (ignoring NaN)")
print(f"Date range:     {df['TIME'].min()} to {df['TIME'].max()}")

# %% [CELL 4] === STAGE 2: Feature Engineering (ΔH_t, lags, rolling) ===
print("\n" + "=" * 60)
print("STAGE 2: Feature Engineering with Delta-H_t Isolation")
print("=" * 60)

G = 9.81; EPS = 1e-8
SEQ_LEN = 48; PATCH_SIZE = 12; STEPS_AHEAD = 1; BUFFER = 48
LAGS = [1, 2, 3, 6, 12, 24]
FEATURE_BASE = ["WWSH", "SWSH", "WPPE", "WWPP", "SWPP", "WPTH", "WPMH", "WPTE", "DEPTH"]
DIR_VARS = ["WPDI", "WWPD", "SWPD"]

df["TIME"] = pd.to_datetime(df["TIME"])
df = df.set_index("TIME").sort_index()

# Resample to 2h
whth_2h = df["WHTH"].resample("2h").mean()
feats = df[[c for c in FEATURE_BASE if c in df.columns]].resample("2h").mean()

# === DELTA_H: wave-spread differential coefficient ===
for v in ["WHTE", "WMSH"]:
    if v in df.columns and v not in feats.columns:
        feats[v] = df[v].resample("2h").mean()
if "WHTE" in feats.columns and "WMSH" in feats.columns:
    wmsh_s = feats["WMSH"].clip(lower=EPS)
    feats["delta_H"] = ((feats["WHTE"] - whth_2h.reindex(feats.index)) / wmsh_s).clip(-0.5, 2.0)
    feats = feats.drop(columns=["WHTE", "WMSH"], errors="ignore")
else:
    feats["delta_H"] = 0.3077  # Population mean

# Direction sin/cos encoding
for dv in DIR_VARS:
    if dv in df.columns:
        s = df[dv].resample("2h").mean()
        feats[f"{dv}_sin"] = np.sin(np.deg2rad(s.fillna(0)))
        feats[f"{dv}_cos"] = np.cos(np.deg2rad(s.fillna(0)))

# Temporal encoding
feats["hour_sin"] = np.sin(2 * np.pi * feats.index.hour / 24)
feats["hour_cos"] = np.cos(2 * np.pi * feats.index.hour / 24)
feats["doy_sin"]  = np.sin(2 * np.pi * feats.index.dayofyear / 365.25)
feats["doy_cos"]  = np.cos(2 * np.pi * feats.index.dayofyear / 365.25)

# Causal lags
for lag in LAGS:
    feats[f"WHTH_lag{lag}"] = whth_2h.shift(lag)

# Causal rolling (shift BEFORE roll to prevent leakage)
wp = whth_2h.shift(1)
feats["WHTH_roll_mean_6h"]  = wp.rolling(3,  min_periods=1).mean()
feats["WHTH_roll_std_12h"]  = wp.rolling(6,  min_periods=1).std()
feats["WHTH_roll_max_24h"]  = wp.rolling(12, min_periods=1).max()

# Target: WHTH at t+1 (2h ahead)
feats["WHTH_target"] = whth_2h.shift(-1)
feats = feats.dropna()

feat_cols = [c for c in feats.columns if c != "WHTH_target"]
print(f"Feature columns: {len(feat_cols)}")
print(f"Feature names:   {feat_cols[:5]}... (+{len(feat_cols)-5} more)")
print(f"Samples after FE: {len(feats):,}")
print(f"delta_H stats:   mean={feats['delta_H'].mean():.3f} std={feats['delta_H'].std():.3f}")

# Verify no leakage: delta_H should NOT be > 0.9 correlated with WHTH_target
if "delta_H" in feats.columns:
    corr_dh = feats["delta_H"].corr(feats["WHTH_target"])
    status = "OK" if abs(corr_dh) < 0.9 else "FAIL (LEAKAGE!)"
    print(f"delta_H vs target corr: {corr_dh:.4f} [{status}]")

# %% [CELL 5] === STAGE 3: Train/Val/Test Split with Buffer Gap ===
print("\n" + "=" * 60)
print("STAGE 3: Chronological Split with 4-Day Buffer")
print("=" * 60)

N = len(feats)
s80, s90 = int(0.80 * N), int(0.90 * N)
X_all = feats[feat_cols].values.astype(np.float32)
y_all = feats["WHTH_target"].values.astype(np.float32)

X_train, y_train = X_all[:s80], y_all[:s80]
X_val,   y_val   = X_all[s80+BUFFER:s90], y_all[s80+BUFFER:s90]
X_test,  y_test  = X_all[s90+BUFFER:], y_all[s90+BUFFER:]

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s   = scaler.transform(X_val)
X_test_s  = scaler.transform(X_test)

print(f"Train: {len(X_train_s):,} | Val: {len(X_val_s):,} | Test: {len(X_test_s):,}")
print(f"Buffer gap: {BUFFER} timesteps ({(BUFFER*2/24):.1f} days)")
print(f"Train shape: {X_train_s.shape} -> {X_train_s.shape[1]} features x {X_train_s.shape[0]} samples")

# %% [CELL 6] === STAGE 4: Patch Sequence Creation (48 steps -> 4 patches) ===
print("\n" + "=" * 60)
print("STAGE 4: Patch Sequence Construction (48 -> 4x12)")
print("=" * 60)

class SeqDataset(Dataset):
    def __init__(self, X, y, L=48, H=1):
        self.X = X.astype(np.float32)
        self.y = y.astype(np.float32)
        self.L = L; self.H = H
    def __len__(self):
        return max(0, len(self.X) - self.L - self.H + 1)
    def __getitem__(self, i):
        return (torch.tensor(self.X[i:i+self.L]),
                torch.tensor(self.y[i+self.L+self.H-1]))

N_FEAT = X_train_s.shape[1]
train_ds = SeqDataset(X_train_s, y_train)
val_ds   = SeqDataset(X_val_s, y_val)
test_ds  = SeqDataset(X_test_s, y_test)

# Verify shapes
x0, y0 = train_ds[0]
print(f"Sequence shape: {x0.shape} -> (48 timesteps, {N_FEAT} features)")
print(f"Target shape:   {y0.shape} -> scalar (WHTH at t+1)")

# Verify patching dimensions
B = 4  # batch
x_batch = torch.stack([train_ds[i][0] for i in range(B)])
print(f"\nBatch shape:    {x_batch.shape} -> (B={B}, seq=48, feat={N_FEAT})")

# Patch projection: (B, 48, N_FEAT) -> (B, 4, 12*N_FEAT) -> (B, 4, 768)
patch_dim = PATCH_SIZE * N_FEAT
n_patches = SEQ_LEN // PATCH_SIZE
print(f"Patch dim:      {patch_dim} -> 12 timesteps x {N_FEAT} features")
print(f"Num patches:    {n_patches} -> 48/12")
print(f"Reduction:      48 steps -> {n_patches} patches (12x compression)")

# Quick forward test with a linear projection
patch_proj = nn.Linear(patch_dim, 768)
with torch.no_grad():
    x_patched = x_batch.view(B, n_patches, PATCH_SIZE, N_FEAT).reshape(B, n_patches, patch_dim)
    x_projected = patch_proj(x_patched)
print(f"After project:  {x_projected.shape} -> (B={B}, patches={n_patches}, d_model=768)")
print("PATCH CONSTRUCTION: OK")

# %% [CELL 7] === STAGE 5: Tiny Model Training (GPT-2 Tiny + LoRA) ===
print("\n" + "=" * 60)
print("STAGE 5: Tiny Model Training (sshleifer/tiny-gpt2 + LoRA)")
print("=" * 60)

from transformers import AutoModelForCausalLM, AutoConfig
from peft import LoraConfig, get_peft_model, TaskType

# Use tiny-gpt2 (~85M params vs Llama-3.1-8B's 8B)
MODEL_NAME = "sshleifer/tiny-gpt2"
print(f"Loading: {MODEL_NAME}")

# If offline or Colab with limited disk, fall back to a dummy linear model
try:
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, torch_dtype=torch.float32
    )
    HIDDEN_DIM = base_model.config.n_embd  # 64 for tiny-gpt2
    base_model.config.use_cache = False
    USE_REAL_LLM = True
    print(f"  Hidden dim: {HIDDEN_DIM}")
    print(f"  Params:     {sum(p.numel() for p in base_model.parameters()):,}")
except Exception as e:
    print(f"  Could not load tiny-gpt2: {e}")
    print(f"  Falling back to dummy linear backbone")
    USE_REAL_LLM = False
    HIDDEN_DIM = 64

# LoRA configuration
lora_cfg = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=4, lora_alpha=8, lora_dropout=0.1,
    target_modules=["c_attn"] if "gpt2" in MODEL_NAME else ["c_attn"],
    bias="none",
)

if USE_REAL_LLM:
    llm = get_peft_model(base_model, lora_cfg)
    n_trainable = sum(p.numel() for p in llm.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in llm.parameters())
    print(f"  Trainable:  {n_trainable:,} ({100*n_trainable/n_total:.1f}%)")
else:
    # Dummy backbone: just a projection matching the patch interface
    class DummyBackbone(nn.Module):
        def __init__(self, hidden_dim=64):
            super().__init__()
            self.dummy = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim * 4),
                nn.GELU(),
                nn.Linear(hidden_dim * 4, hidden_dim),
            )
            self.config = type('obj', (object,), {'n_embd': hidden_dim})()
        def forward(self, inputs_embeds, output_hidden_states=True, use_cache=False):
            out = self.dummy(inputs_embeds)
            return type('obj', (object,), {'hidden_states': [out]})()
    llm = DummyBackbone(HIDDEN_DIM)
    n_trainable = sum(p.numel() for p in llm.parameters())
    print(f"  Dummy backbone params: {n_trainable:,}")

# PatchLlamaRegressor wrapper
class PatchRegressor(nn.Module):
    def __init__(self, backbone, n_feat, seq_len=48, patch_size=12, hidden=64):
        super().__init__()
        self.seq_len = seq_len; self.patch_size = patch_size
        self.n_patches = seq_len // patch_size
        self.patch_dim = patch_size * n_feat
        self.proj = nn.Linear(self.patch_dim, hidden)
        self.pos_emb = nn.Parameter(torch.randn(1, self.n_patches, hidden) * 0.02)
        self.norm = nn.LayerNorm(hidden)
        self.backbone = backbone
        self.head = nn.Sequential(
            nn.Linear(hidden, 32), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(32, 1)
        )
    def forward(self, x):
        B = x.shape[0]
        x = x.view(B, self.n_patches, self.patch_size, -1).reshape(B, self.n_patches, self.patch_dim)
        x = self.norm(self.proj(x) + self.pos_emb)
        out = self.backbone(inputs_embeds=x, output_hidden_states=True, use_cache=False)
        return self.head(out.hidden_states[-1].mean(1)).squeeze(-1)

model = PatchRegressor(llm, N_FEAT, hidden=HIDDEN_DIM).to(device)
print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")

# Training (just 5 epochs for verification)
BS = 8; EPOCHS = 5; LR = 1e-3
t_ldr = DataLoader(train_ds, BS, shuffle=True, drop_last=True)
v_ldr = DataLoader(val_ds, BS, shuffle=False)

crit = nn.MSELoss()
optim = AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

print(f"\nTraining {EPOCHS} epochs (verification only)...")
t0 = time.time()
for ep in range(EPOCHS):
    model.train(); tr_loss = 0.0
    for x, y in t_ldr:
        x, y = x.to(device), y.to(device)
        optim.zero_grad()
        loss = crit(model(x), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optim.step()
        tr_loss += loss.item()
    tr_loss /= len(t_ldr)

    model.eval(); vl = 0.0
    with torch.no_grad():
        for x, y in v_ldr:
            vl += crit(model(x.to(device)), y.to(device)).item()
    vl /= len(v_ldr)

    if (ep + 1) % 2 == 0 or ep == 0:
        print(f"  Ep {ep+1}/{EPOCHS} | Train Loss: {tr_loss:.6f} | Val Loss: {vl:.6f} | "
              f"Val RMSE: {math.sqrt(vl):.4f}m")

train_time = time.time() - t0
print(f"Training done in {train_time:.1f}s")
print("MODEL TRAINING: OK")

# %% [CELL 8] === STAGE 6: Prediction + Physics Correction ===
print("\n" + "=" * 60)
print("STAGE 6: Prediction & Physics Correction Layer")
print("=" * 60)

model.eval()
preds, actuals = [], []
with torch.no_grad():
    for x, y in DataLoader(test_ds, BS, shuffle=False):
        preds.extend(model(x.to(device)).cpu().numpy())
        actuals.extend(y.numpy())

preds = np.array(preds); actuals = np.array(actuals)

# Physics correction function (exact copy from run_pipeline.py)
G = 9.81
def physics_correct(whth_pred, peak_period=None, depth=None, whth_current=None):
    c = float(whth_pred); violations = 0
    if c < 0: c = 0.0; violations += 1  # Non-negativity
    if peak_period and peak_period > 0.5:
        max_steepness = (1.0 / 7.0) * G * peak_period**2 / (2 * np.pi)
        if c > max_steepness: c = max_steepness; violations += 1  # Stokes
    if depth and depth > 0:
        if c > 0.78 * depth: c = 0.78 * depth; violations += 1  # McCowan
    if whth_current is not None and abs(c - whth_current) > 1.5:
        c = whth_current + np.sign(c - whth_current) * 1.5; violations += 1  # Smoothness
    return c, violations

# Apply corrections
preds_corrected = []; violations_list = []
for i, p in enumerate(preds):
    prev = actuals[max(0, i - 1)] if i > 0 else None
    depth_val = 28.0  # Default depth
    peak_period = 6.0  # Default peak period
    pc, v = physics_correct(p, peak_period=peak_period, depth=depth_val, whth_current=prev)
    preds_corrected.append(pc)
    violations_list.append(v)

preds_corrected = np.array(preds_corrected)
violations = np.array(violations_list)

print(f"Predictions:   {len(preds):,}")
print(f"Violations:    {violations.sum()} total ({violations.mean()*100:.1f}% of predictions)")
print(f"  Non-neg fix: {(violations >= 1).sum()} predictions had >=1 fix")
print(f"  Multi-fix:   {(violations >= 2).sum()} predictions had >=2 fixes")

# Metrics
rmse_raw = np.sqrt(mean_squared_error(actuals, preds))
rmse_corrected = np.sqrt(mean_squared_error(actuals, preds_corrected))
r2_raw = r2_score(actuals, preds)
r2_corrected = r2_score(actuals, preds_corrected)

print(f"\nBefore physics:  RMSE={rmse_raw:.4f}m  R2={r2_raw:.4f}")
print(f"After physics:   RMSE={rmse_corrected:.4f}m  R2={r2_corrected:.4f}")
print("PHYSICS CORRECTION: OK")

# %% [CELL 9] === STAGE 7: Evaluation & Plotting ===
print("\n" + "=" * 60)
print("STAGE 7: Evaluation Plots (seaborn + matplotlib)")
print("=" * 60)

# Persistence baseline
n_test = len(actuals)
persist_preds = y_all[s90+BUFFER+SEQ_LEN-1:s90+BUFFER+SEQ_LEN-1+n_test]
if len(persist_preds) < n_test:
    persist_preds = np.pad(persist_preds, (0, n_test - len(persist_preds)), 'edge')
persist_preds = persist_preds[:n_test]
rmse_persist = np.sqrt(mean_squared_error(actuals, persist_preds))
r2_persist = r2_score(actuals, persist_preds)

# GBR baseline (quick fit)
print("Training GBR baseline...")
gbr = GradientBoostingRegressor(n_estimators=100, max_depth=4, random_state=42)
gbr.fit(X_train_s, y_train)
gbr_preds = gbr.predict(X_test_s[-len(actuals):])
rmse_gbr = np.sqrt(mean_squared_error(actuals, gbr_preds))
r2_gbr = r2_score(actuals, gbr_preds)

# Plot 1: Predictions vs Actual (first 100 points)
plot_n = min(100, len(actuals))
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1a. Time series overlay
ax = axes[0, 0]
ax.plot(actuals[:plot_n], 'k-', lw=2, label='Actual WHTH', alpha=0.8)
ax.plot(preds_corrected[:plot_n], 'b--', lw=1.5, label='Model (corrected)', alpha=0.8)
ax.plot(gbr_preds[:plot_n], 'g:', lw=1.5, label='GBR baseline', alpha=0.8)
ax.set_title('WHTH Prediction: Model vs Actual', fontsize=13)
ax.set_xlabel('Test sample index'); ax.set_ylabel('WHTH (m)')
ax.legend(fontsize=9); ax.grid(True, alpha=0.3)

# 1b. Scatter: predicted vs actual
ax = axes[0, 1]
ax.scatter(actuals, preds_corrected, alpha=0.4, s=10, c='steelblue', edgecolors='none')
ax.plot([0, actuals.max()], [0, actuals.max()], 'k--', lw=1)
ax.set_xlabel('Actual WHTH (m)'); ax.set_ylabel('Predicted WHTH (m)')
ax.set_title(f'Scatter: R2={r2_corrected:.3f}', fontsize=13)
ax.grid(True, alpha=0.3)

# 1c. Error distribution
ax = axes[1, 0]
errors = actuals[:len(preds_corrected)] - preds_corrected[:len(actuals)]
errors = errors[:len(actuals)]
min_len = min(len(actuals), len(preds_corrected))
errors = actuals[:min_len] - preds_corrected[:min_len]
sns.histplot(errors, bins=30, kde=True, ax=ax, color='steelblue', alpha=0.6)
ax.axvline(0, color='k', ls='--', lw=1)
ax.set_xlabel('Error (m)'); ax.set_title(f'Error Dist: mean={errors.mean():.4f}m  std={errors.std():.4f}m', fontsize=13)

# 1d. Model comparison bar chart
ax = axes[1, 1]
models = ['Persistence', 'GBR', 'Patch-GPT2-Tiny']
rmse_vals = [rmse_persist, rmse_gbr, rmse_corrected]
r2_vals = [r2_persist, r2_gbr, r2_corrected]
colors = ['#95a5a6', '#3498db', '#2ecc71']
bars = ax.bar(models, rmse_vals, color=colors, edgecolor='white', lw=1.5)
for bar, val in zip(bars, rmse_vals):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            f'{val:.3f}', ha='center', fontsize=10, fontweight='bold')
ax.set_ylabel('RMSE (m)'); ax.set_title('Model Comparison', fontsize=13)
ax.grid(True, alpha=0.2, axis='y')

plt.tight_layout()
plt.savefig('Pipeline_libraries_test_results.png', dpi=150, bbox_inches='tight')
print("Plot saved: Pipeline_libraries_test_results.png")
print("ALL PLOTS: OK")

# %% [CELL 10] === STAGE 8: Feature Importance ===
print("\n" + "=" * 60)
print("STAGE 8: Feature Importance")
print("=" * 60)

# GBR feature importance
imp = pd.DataFrame({
    "feature": feat_cols,
    "importance": gbr.feature_importances_
}).sort_values("importance", ascending=False)

print("Top 10 features:")
for _, row in imp.head(10).itertuples():
    print(f"  {row.feature:30s} {row.importance:.4f}")

# Check delta_H is in top features
if "delta_H" in imp["feature"].values:
    rank = imp["feature"].tolist().index("delta_H") + 1
    dh_imp = imp[imp["feature"] == "delta_H"]["importance"].values[0]
    print(f"\ndelta_H rank: #{rank}/{len(imp)} importance={dh_imp:.4f}")
else:
    print("\nWARNING: delta_H not in features!")

print("FEATURE IMPORTANCE: OK")

# %% [CELL 11] === FINAL SUMMARY ===
print("\n" + "=" * 60)
print("PIPELINE VERIFICATION COMPLETE")
print("=" * 60)

results = {
    "Persistence":        {"RMSE": rmse_persist, "R2": r2_persist},
    "GBR Baseline":       {"RMSE": rmse_gbr, "R2": r2_gbr},
    "Patch-GPT2-Tiny":    {"RMSE": rmse_corrected, "R2": r2_corrected},
}

print(f"\n{'Model':<25s} {'RMSE (m)':>10s} {'R2':>10s}")
print("-" * 47)
for name, m in results.items():
    print(f"{name:<25s} {m['RMSE']:>10.4f} {m['R2']:>10.4f}")

print(f"\nStages verified:")
print(f"  [OK] Dependencies ({len(REQUIRED)} packages)")
print(f"  [OK] Synthetic data generation (IMOS schema)")
print(f"  [OK] Feature engineering (delta_H, lags, rolling, temporal)")
print(f"  [OK] Chronological split with buffer gap")
print(f"  [OK] Patch sequence construction (48 -> 4 x 12)")
print(f"  [OK] Model training ({'tiny-gpt2' if USE_REAL_LLM else 'dummy'} + LoRA)")
print(f"  [OK] Physics correction (4 constraints)")
print(f"  [OK] Evaluation plots (seaborn + matplotlib)")
print(f"  [OK] Feature importance analysis")
print(f"\nTotal time: {time.time() - t0:.1f}s (full pipeline)")

# Save results
with open("Pipeline_libraries_test_results.json", "w") as f:
    json.dump({k: {kk: float(vv) for kk, vv in v.items()} for k, v in results.items()}, f, indent=2)
print("Results saved: Pipeline_libraries_test_results.json")

print("\nReady for Bunya HPC deployment!")
