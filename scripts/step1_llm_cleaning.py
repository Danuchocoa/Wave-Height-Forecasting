#!/usr/bin/env python3
"""
================================================================================
STEP 1: LLM-Inspired Data Cleaning via Autoregressive Token Modeling
================================================================================

Concept:
  Treat the WHTH wave time-series as a "language". Discretize continuous
  measurements into discrete tokens, train a small autoregressive model
  (LSTM) to predict the next token, and flag records where the model
  assigns unexpectedly low probability as anomalous.

  This mirrors how LLMs detect out-of-distribution text: high perplexity
  = "the model has never seen patterns like this before".

Outputs:
  - anomaly_lstm.pt              Trained model weights
  - cleaned_data.csv             Original data + anomaly_score + anomaly_flag
  - figures_step1/               Diagnostic plots

Usage:
  python step1_llm_cleaning.py

Requirements:
  pandas, numpy, matplotlib, scipy, torch, scikit-learn
================================================================================
"""

import os, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats as sp_stats

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
warnings.filterwarnings("ignore")
np.random.seed(42)
torch.manual_seed(42)

DATA_PATH   = "IMOS_-_National_Mooring_Network_-_Wave_time-series(1).csv"
MODEL_DIR   = Path("models")
FIG_DIR     = Path("figures_step1")
MODEL_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

# Tokenization
N_BINS        = 80                # quantile bins for WHTH
VOCAB_SIZE    = N_BINS + 2        # 0=PAD, 1..N_BINS=bins, N_BINS+1=reserved
PAD_TOKEN     = 0
CONTEXT_LEN   = 48                # 4 days at 2h resolution
GAP_THRESHOLD = 24.0              # hours — split sequences at gaps > this
MIN_SEQ_LEN   = CONTEXT_LEN + 1   # need context+1 for one training sample

# Model (smaller for CPU)
EMBED_DIM     = 64
HIDDEN_DIM    = 128
NUM_LAYERS    = 2
DROPOUT       = 0.3
BATCH_SIZE    = 128
EPOCHS        = 60
LR            = 3e-4
WEIGHT_DECAY  = 1e-3
PATIENCE      = 15

# Anomaly
ANOMALY_PCT   = 95

DEVICE = torch.device("cpu")
print(f"Device: {DEVICE}")


# =============================================================================
# 1. DATA LOADING
# =============================================================================
print("\n" + "=" * 70)
print("[1/7] Loading WHTH time series")
print("=" * 70)

df_raw = pd.read_csv(DATA_PATH, low_memory=False, na_values=[""])
df_raw["TIME"] = pd.to_datetime(df_raw["TIME"], errors="coerce")
df = df_raw.set_index("TIME").sort_index()

# Extract WHTH
whth_all = df[["WHTH", "WHTH_quality_control"]].copy()
whth_all["label"] = "unknown"
whth_all.loc[whth_all["WHTH_quality_control"].isin([0,1]) & whth_all["WHTH"].notna(), "label"] = "good"
whth_all.loc[(whth_all["WHTH_quality_control"]==4) & whth_all["WHTH"].notna(), "label"] = "suspect"
whth_all.loc[whth_all["WHTH"].isna(), "label"] = "missing"

print(f"Total: {len(whth_all)} | Good: {(whth_all['label']=='good').sum()} | "
      f"Suspect: {(whth_all['label']=='suspect').sum()} | Missing: {(whth_all['label']=='missing').sum()}")

# Resample to 2h
whth_2h      = whth_all["WHTH"].resample("2h").mean()
qc_2h        = whth_all["WHTH_quality_control"].resample("2h").first()

whth_2h_df = pd.DataFrame({"WHTH": whth_2h, "QC": qc_2h})
whth_2h_df["label"] = "missing"
good_mask    = whth_2h_df["QC"].isin([0,1]) & whth_2h_df["WHTH"].notna()
suspect_mask = (whth_2h_df["QC"] == 4) & whth_2h_df["WHTH"].notna()
whth_2h_df.loc[good_mask, "label"]    = "good"
whth_2h_df.loc[suspect_mask, "label"] = "suspect"

n_good    = (whth_2h_df["label"] == "good").sum()
n_suspect = (whth_2h_df["label"] == "suspect").sum()
n_miss    = (whth_2h_df["label"] == "missing").sum()
print(f"2h-resampled: {len(whth_2h_df)} | Good: {n_good} | Suspect: {n_suspect} | Missing: {n_miss}")


# =============================================================================
# 2. TOKENIZATION
# =============================================================================
print("\n" + "=" * 70)
print("[2/7] Tokenizing WHTH")
print("=" * 70)

good_vals = whth_2h_df[whth_2h_df["label"] == "good"]["WHTH"].dropna().values
# Compute quantile bins
raw_edges = np.quantile(good_vals, np.linspace(0, 1, N_BINS + 1))
# Make strictly monotonic
bin_edges = np.unique(np.round(raw_edges, 6))
# Expand edges
bin_edges[0]  = -np.inf
bin_edges[-1] = np.inf
actual_bins = len(bin_edges) - 1
print(f"Requested bins: {N_BINS}, actual: {actual_bins}")
print(f"WHTH range (good): [{good_vals.min():.3f}, {good_vals.max():.3f}] m")

def value_to_token(val):
    if np.isnan(val):
        return PAD_TOKEN
    return np.digitize(val, bin_edges[1:-1]) + 1

whth_2h_df["token"] = whth_2h_df["WHTH"].apply(value_to_token)
good_tokens = whth_2h_df[whth_2h_df["label"] == "good"]["token"]
print(f"Unique tokens in good data: {good_tokens.nunique()}")


# =============================================================================
# 3. BUILD SEQUENCES & DATASET
# =============================================================================
print("\n" + "=" * 70)
print("[3/7] Building sequences")
print("=" * 70)

def find_sequences(series, gap_hours=GAP_THRESHOLD, min_len=MIN_SEQ_LEN):
    """Split a time-indexed Series into continuous token arrays."""
    diffs = series.index.to_series().diff().dt.total_seconds() / 3600.0
    breaks = [0] + list(np.where(diffs > gap_hours)[0]) + [len(series)]
    seqs = []
    seq_indices = []  # store (start_idx_in_series, end_idx_in_series)
    for i in range(len(breaks) - 1):
        s, e = breaks[i], breaks[i + 1]
        if e - s >= min_len:
            seqs.append(series.iloc[s:e].values.astype(np.int64))
            seq_indices.append((series.index[s], series.index[e-1]))
    return seqs, seq_indices

good_series = whth_2h_df[whth_2h_df["label"] == "good"]["token"]
good_seqs, _ = find_sequences(good_series)

print(f"Good sequences (len>={MIN_SEQ_LEN}, gap<={GAP_THRESHOLD}h): {len(good_seqs)}")
if len(good_seqs) > 0:
    lens = [len(s) for s in good_seqs]
    print(f"  Seq lengths: min={min(lens)}, median={np.median(lens):.0f}, max={max(lens)}")
    print(f"  Total tokens: {sum(lens)}")

class TokenDataset(Dataset):
    def __init__(self, sequences, ctx=CONTEXT_LEN):
        self.ctx = ctx
        self.samples = []
        for seq in sequences:
            seq = np.array(seq, dtype=np.int64)
            for i in range(ctx, len(seq)):
                self.samples.append((
                    torch.tensor(seq[i-ctx:i], dtype=torch.long),
                    torch.tensor(seq[i], dtype=torch.long),
                ))

    def __len__(self): return len(self.samples)
    def __getitem__(self, i): return self.samples[i]

# 80/20 split by sequence
n_seqs = len(good_seqs)
perm = np.random.permutation(n_seqs)
n_tr = int(0.8 * n_seqs)
train_ds = TokenDataset([good_seqs[i] for i in perm[:n_tr]])
val_ds   = TokenDataset([good_seqs[i] for i in perm[n_tr:]])
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

print(f"Training samples: {len(train_ds):,} | Validation: {len(val_ds):,}")


# =============================================================================
# 4. MODEL
# =============================================================================
print("\n" + "=" * 70)
print("[4/7] Defining LSTM model")
print("=" * 70)

class WaveLSTM(nn.Module):
    def __init__(self, vocab=VOCAB_SIZE, embed=EMBED_DIM, hidden=HIDDEN_DIM,
                 layers=NUM_LAYERS, dp=DROPOUT):
        super().__init__()
        self.embedding = nn.Embedding(vocab, embed, padding_idx=PAD_TOKEN)
        self.lstm = nn.LSTM(embed, hidden, layers, batch_first=True, dropout=dp)
        self.dropout = nn.Dropout(dp)
        self.head = nn.Linear(hidden, vocab)

    def forward(self, x, hidden=None):
        emb = self.dropout(self.embedding(x))
        out, hidden = self.lstm(emb, hidden)
        logits = self.head(out[:, -1, :])
        return logits, hidden

model = WaveLSTM().to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print(f"Parameters: {n_params:,} (~{n_params/1e6:.2f}M)")

criterion = nn.CrossEntropyLoss(ignore_index=PAD_TOKEN)
optimizer = AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=LR/100)


# =============================================================================
# 5. TRAINING
# =============================================================================
print("\n" + "=" * 70)
print("[5/7] Training")
print("=" * 70)

history = {"train": [], "val": [], "ppl": []}
best_val = float("inf")
pat = 0

for epoch in range(EPOCHS):
    model.train()
    tr_loss = 0.0
    for ctx, tgt in train_loader:
        ctx, tgt = ctx.to(DEVICE), tgt.to(DEVICE)
        optimizer.zero_grad()
        logits, _ = model(ctx)
        loss = criterion(logits, tgt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        tr_loss += loss.item()
    tr_loss /= len(train_loader)

    model.eval()
    v_loss = 0.0
    with torch.no_grad():
        for ctx, tgt in val_loader:
            logits, _ = model(ctx.to(DEVICE))
            v_loss += criterion(logits, tgt.to(DEVICE)).item()
    v_loss /= len(val_loader)
    v_ppl = np.exp(v_loss)

    history["train"].append(tr_loss)
    history["val"].append(v_loss)
    history["ppl"].append(v_ppl)
    scheduler.step()

    if (epoch+1) % 5 == 0 or epoch == 0:
        print(f"Ep {epoch+1:3d} | TrLoss {tr_loss:.4f} | VaLoss {v_loss:.4f} | VaPPL {v_ppl:.2f}")

    if v_loss < best_val:
        best_val = v_loss
        pat = 0
        torch.save(model.state_dict(), MODEL_DIR / "anomaly_lstm.pt")
    else:
        pat += 1
        if pat >= PATIENCE:
            print(f"Early stop @ epoch {epoch+1}")
            break

model.load_state_dict(torch.load(MODEL_DIR / "anomaly_lstm.pt", weights_only=True))
print(f"Best val PPL: {np.exp(best_val):.2f} | Random baseline PPL: {VOCAB_SIZE:.0f}")

# Training curves
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(history["train"], label="Train", color="steelblue")
axes[0].plot(history["val"], label="Val", color="darkorange")
axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
axes[0].set_title("Training & Validation Loss"); axes[0].legend(); axes[0].grid(True, alpha=0.3)
axes[1].plot(history["ppl"], color="darkorange")
axes[1].axhline(VOCAB_SIZE, color="gray", linestyle="--", label=f"Random ({VOCAB_SIZE})")
axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Perplexity")
axes[1].set_title("Validation Perplexity"); axes[1].legend(); axes[1].grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig(FIG_DIR / "s1_training_curves.png", dpi=200, bbox_inches="tight")
plt.close(fig)


# =============================================================================
# 6. PER-RECORD ANOMALY SCORING
# =============================================================================
print("\n" + "=" * 70)
print("[6/7] Per-record anomaly scoring")
print("=" * 70)

@torch.no_grad()
def score_record(tokens_series, idx):
    """Compute NLL for the token at position `idx` given preceding CONTEXT_LEN tokens.
       Returns NaN if insufficient context."""
    if idx < CONTEXT_LEN:
        return np.nan
    # Get context: CONTEXT_LEN tokens ending just before idx
    ctx_start = idx - CONTEXT_LEN
    ctx_tokens = tokens_series.iloc[ctx_start:idx].values
    if len(ctx_tokens) < CONTEXT_LEN:
        return np.nan
    # Check for gaps in context
    times = tokens_series.index[ctx_start:idx]
    diffs = times.to_series().diff().dt.total_seconds() / 3600.0
    if diffs.max() > GAP_THRESHOLD:
        return np.nan  # gap in context

    ctx = torch.tensor(ctx_tokens, dtype=torch.long).unsqueeze(0).to(DEVICE)
    tgt = torch.tensor(tokens_series.iloc[idx], dtype=torch.long).to(DEVICE)
    model.eval()
    logits, _ = model(ctx)
    return criterion(logits, tgt.unsqueeze(0)).item()

# Score all records
print("Scoring all records (this may take a minute)...")
tokens_all = whth_2h_df["token"]
n_total = len(tokens_all)
scores = np.full(n_total, np.nan)

# Only score records where we have context and the target is not PAD
for i in range(CONTEXT_LEN, n_total):
    if tokens_all.iloc[i] == PAD_TOKEN:
        continue
    # Check context: all tokens must be non-PAD and within gap threshold
    ctx_range = tokens_all.iloc[i-CONTEXT_LEN:i]
    if (ctx_range == PAD_TOKEN).any():
        continue
    times = ctx_range.index.to_series()
    if times.diff().dt.total_seconds().max() / 3600.0 > GAP_THRESHOLD:
        continue
    scores[i] = score_record(tokens_all, i)

whth_2h_df["anomaly_score"] = scores
n_scored = (~np.isnan(scores)).sum()
print(f"Records scored: {n_scored} / {n_total}")

# Compute threshold from training (good) data only
good_idx = whth_2h_df["label"] == "good"
good_scores = whth_2h_df.loc[good_idx, "anomaly_score"].dropna()
threshold = np.percentile(good_scores, ANOMALY_PCT)
print(f"Good-score stats: mean={good_scores.mean():.4f}, std={good_scores.std():.4f}")
print(f"Threshold ({ANOMALY_PCT}th %ile): {threshold:.4f}")

# Flagging
whth_2h_df["anomaly_flag"] = (whth_2h_df["anomaly_score"] > threshold).astype(int)

# Evaluate
suspect_idx = whth_2h_df["label"] == "suspect"
good_scored = good_scores
suspect_scored = whth_2h_df.loc[suspect_idx, "anomaly_score"].dropna()

flagged_good    = (good_scores > threshold).sum()
flagged_suspect = (suspect_scored > threshold).sum()

print(f"\n--- Results ---")
print(f"Good records scored:     {len(good_scored)}")
print(f"Suspect records scored:  {len(suspect_scored)}")
print(f"Good flagged:     {flagged_good} / {len(good_scored)} "
      f"({100*flagged_good/len(good_scored):.1f}%)")
print(f"Suspect flagged:  {flagged_suspect} / {len(suspect_scored)} "
      f"({100*flagged_suspect/len(suspect_scored):.1f}%)")

if len(suspect_scored) > 5:
    u, p = sp_stats.mannwhitneyu(suspect_scored, good_scored, alternative="greater")
    print(f"Mann-Whitney U (suspect > good): p = {p:.6f}")
    if p < 0.05:
        print("--> Suspect records have significantly higher anomaly scores. GOOD.")
    else:
        print("--> No significant difference. Suspect patterns may be subtle in WHTH alone.")

    # Effect size
    cohens_d = (suspect_scored.mean() - good_scored.mean()) / np.sqrt(
        (suspect_scored.var() + good_scored.var()) / 2)
    print(f"Cohen's d = {cohens_d:.4f} (effect size)")


# =============================================================================
# 7. SAVE & DIAGNOSTICS
# =============================================================================
print("\n" + "=" * 70)
print("[7/7] Saving")
print("=" * 70)

# Map anomaly scores from 2h resolution back to original records
orig_scores = np.full(len(df), np.nan)
orig_flags  = np.zeros(len(df), dtype=int)

for i, t in enumerate(df.index):
    idx = whth_2h_df.index.get_indexer([t], method="nearest")[0]
    if 0 <= idx < len(whth_2h_df):
        time_diff = abs((whth_2h_df.index[idx] - t).total_seconds()) / 3600.0
        if time_diff <= 1.0:  # within 1 hour
            orig_scores[i] = whth_2h_df["anomaly_score"].iloc[idx]
            orig_flags[i]  = whth_2h_df["anomaly_flag"].iloc[idx]

df_out = df.copy()
df_out["anomaly_score"] = orig_scores
df_out["anomaly_flag"]  = orig_flags
# Standardize scores for readability (z-score relative to good mean)
good_mean = good_scores.mean()
good_std  = good_scores.std()
df_out["anomaly_score_z"] = (orig_scores - good_mean) / good_std

# Write cleaned CSV
df_out.to_csv("cleaned_data.csv")
print("Saved cleaned_data.csv (anomaly_score, anomaly_score_z, anomaly_flag)")

# --- Diagnostic figures ---
fig, axes = plt.subplots(2, 2, figsize=(14, 9))

# 1. Score distributions
ax = axes[0, 0]
ax.hist(good_scored, bins=60, alpha=0.7, color="steelblue",
        density=True, label=f"Good (n={len(good_scored)})")
if len(suspect_scored) > 0:
    ax.hist(suspect_scored, bins=30, alpha=0.7, color="red",
            density=True, label=f"Suspect (n={len(suspect_scored)})")
ax.axvline(threshold, color="black", linestyle="--", linewidth=2,
           label=f"Threshold ({ANOMALY_PCT}th %ile)")
ax.set_xlabel("Anomaly Score (NLL)"); ax.set_ylabel("Density")
ax.set_title("Per-Record Anomaly Score Distribution")
ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

# 2. Scores over time
ax = axes[0, 1]
sample = whth_2h_df["anomaly_score"].dropna().iloc[::30]
ax.plot(sample.index, sample.values, linewidth=0.5, color="steelblue", alpha=0.7)
ax.axhline(threshold, color="red", linestyle="--", linewidth=1.5, label=f"Threshold")
suspect_times = whth_2h_df[whth_2h_df["label"] == "suspect"].index
suspect_scores = whth_2h_df.loc[suspect_times, "anomaly_score"].dropna()
ax.scatter(suspect_scores.index, suspect_scores.values,
          s=10, color="red", alpha=0.6, label="QC=4 (suspect)", zorder=5)
ax.set_xlabel("Time"); ax.set_ylabel("Anomaly Score (NLL)")
ax.set_title("Anomaly Scores Over Time"); ax.legend(fontsize=7); ax.grid(True, alpha=0.3)

# 3. Token distribution
ax = axes[1, 0]
ax.hist(whth_2h_df[good_mask]["token"], bins=actual_bins, alpha=0.7,
        color="steelblue", density=True, label="Good")
if n_suspect > 0:
    ax.hist(whth_2h_df[suspect_mask]["token"], bins=actual_bins, alpha=0.5,
            color="red", density=True, label="Suspect")
ax.set_xlabel("Token ID"); ax.set_ylabel("Density")
ax.set_title("Token Distribution by Data Quality"); ax.legend(fontsize=8)

# 4. Flag rate comparison
ax = axes[1, 1]
cats = ["Good\n(QC=0/1)", "Suspect\n(QC=4)"]
rates = [
    100 * flagged_good / len(good_scored) if len(good_scored) > 0 else 0,
    100 * flagged_suspect / len(suspect_scored) if len(suspect_scored) > 0 else 0,
]
bars = ax.bar(cats, rates, color=["steelblue", "red"], alpha=0.85, edgecolor="white")
ax.set_ylabel("% Flagged as Anomalous")
ax.set_title("Anomaly Flag Rate by QC Category")
for bar, val in zip(bars, rates):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
            f"{val:.1f}%", ha="center", fontsize=11, fontweight="bold")
ax.set_ylim(0, max(rates) * 1.3 + 2)
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
fig.savefig(FIG_DIR / "s1_anomaly_diagnostics.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print("Saved figures_step1/s1_anomaly_diagnostics.png")

# --- Summary ---
print("\n" + "=" * 70)
print("STEP 1 — SUMMARY")
print("=" * 70)
print(f"""
  Tokenization:  {actual_bins} bins covering [{good_vals.min():.2f}, {good_vals.max():.2f}] m WHTH
  Vocabulary:    {VOCAB_SIZE} tokens ({N_BINS} bins + 2 special)
  Model:         LSTM ({n_params:,} params)
                   Embed({VOCAB_SIZE},{EMBED_DIM}) -> LSTM({EMBED_DIM},{HIDDEN_DIM},layers={NUM_LAYERS})
  Training:      {len(train_ds):,} train / {len(val_ds):,} val samples
                 Best val PPL: {np.exp(best_val):.2f} (random={VOCAB_SIZE})
  Anomaly:       {n_scored} records scored
                 Threshold: {threshold:.4f} ({ANOMALY_PCT}th %ile of good NLL)
                 Good flagged:     {flagged_good}/{len(good_scored)} ({100*flagged_good/len(good_scored):.1f}%)
                 Suspect flagged:  {flagged_suspect}/{len(suspect_scored)} ({100*flagged_suspect/len(suspect_scored):.1f}%)
  Outputs:       cleaned_data.csv, models/anomaly_lstm.pt, figures_step1/
""")
print("STEP 1 COMPLETE.")
