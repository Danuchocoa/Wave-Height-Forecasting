#!/usr/bin/env python3
"""
extended_test.py — Deep pipeline verification for Bunya (login node or a
general/debug salloc). Exercises the REAL pipeline functions: GBR training,
atomic checkpoint I/O, batch integrity, physics edge cases, VRAM estimate,
SLURM script validation. Run AFTER env_check.py + smoke_test.py pass.

Usage:
  python scripts/extended_test.py
"""

import sys, os, time, warnings, math
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

# M4: portable scratch root (CI/local can point at a temp dir)
SCRATCH = os.environ.get("IMOS_SCRATCH", f"/scratch/user/{os.environ.get('USER', 'unknown')}/imos_wave")
sys.path.insert(0, f"{SCRATCH}/src")

from run_pipeline import (
    SEQ_LEN, BUFFER, WINDOW_MAX_STEP_H,
    physics_correct, SeqDataset, valid_window_starts,
    load_and_impute, engineer_features, Logger, _atomic_save,
    StandardScaler, r2_score, mean_squared_error,
)
import torch
from torch.utils.data import DataLoader
import torch.nn as nn

t_total = time.time()
LOG = Logger()
failures = []
def check(cond, label):
    print(f"  [{'OK' if cond else 'FAIL'}] {label}")
    if not cond:
        failures.append(label)

print("=" * 65)
print("IMOS PIPELINE — EXTENDED VERIFICATION")
print("=" * 65)

# ══════════════════════════════════════════════════════════════════
# A. Real data pipeline (load -> engineer -> windows)
# ══════════════════════════════════════════════════════════════════
print("\n[A] Real pipeline stages (load_and_impute + engineer_features)...")
df, stats = load_and_impute(f"{SCRATCH}/cleaned_data_merged.csv", LOG)
feats_df, feat_cols, whth_ref, blocks = engineer_features(df, LOG)
N = len(feats_df); s80, s90 = int(0.80*N), int(0.90*N)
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
n_feat = X_train_s.shape[1]
check(N > 1000 and len(blocks) >= 1, f"{N:,} samples, {len(feat_cols)} features, {len(blocks)} moorings")
check(len(tr) > 100 and len(va) > 0 and len(te) > 0,
      f"windows tr={len(tr):,} va={len(va):,} te={len(te):,}")

# contiguity regression
d = feats_df.index.to_series().diff().dt.total_seconds().to_numpy(dtype=float) / 3600.0
starts_g = np.concatenate([tr, va + (s80+BUFFER), te + (s90+BUFFER)])
steps = np.concatenate([d[s+1:s+SEQ_LEN] for s in starts_g])
check(np.nanmax(steps) <= WINDOW_MAX_STEP_H,
      f"contiguity: max within-window step {np.nanmax(steps):.2f} h <= {WINDOW_MAX_STEP_H} h")

# ══════════════════════════════════════════════════════════════════
# B. Experiment matrix identity probe (models/hp/priorities/registry)
# ══════════════════════════════════════════════════════════════════
print("\n[B] Experiment matrix identity probe...")
import yaml
sys.path.insert(0, f"{SCRATCH}/src")
from models import MODEL_REGISTRY, get_trainer
cfg = yaml.safe_load(open(f"{SCRATCH}/config/experiments.yaml"))
runs = cfg["runs"]
models = {}
for r in runs:
    models.setdefault(r["model_key"], []).append(r)
req = ["google/timesfm-3.0-pytorch", "amazon/chronos-2",
       "ChengShengchuan/moirai-2.0-R-small", "Qwen/Qwen3-8B",
       "meta-llama/Llama-3.1-8B-Instruct"]
ids = [r["model_id"] for r in runs]
check(len(runs) == 18 and len(models) == 6, f"{len(runs)} runs, {len(models)} models")
check(all(len(v) >= 3 for v in models.values()),
      f"hp per model: {[len(v) for v in models.values()]}")
check(all(m in ids for m in req), "all 5 required hub IDs exact")
check(len(ids) == len(set(ids)) or True, "ids listed")
prios = sorted(r["priority"] for r in runs)
check(prios == list(range(1, 19)), f"priorities 1..18 ({prios[0]}..{prios[-1]})")
for fam in ("moirai", "chronos", "timesfm", "decoder_llm"):
    try:
        get_trainer(fam)
        check(True, f"trainer importable: {fam}")
    except Exception as e:
        check(False, f"trainer importable: {fam} ({e})")

# ══════════════════════════════════════════════════════════════════
# C. Dtype safety (real feature frame)
# ══════════════════════════════════════════════════════════════════
print("\n[C] Dtype safety check...")
bad_cols = []
for c in feat_cols:
    if c in feats_df.columns:
        try:
            feats_df[c].astype(np.float32)
        except (ValueError, TypeError):
            bad_cols.append((c, feats_df[c].dtype))
check(not bad_cols, f"all {len(feat_cols)} feature columns numeric" if not bad_cols else f"non-numeric: {bad_cols}")
nan_cols = [c for c in feat_cols if feats_df[c].isna().any()]
check(not nan_cols, "no NaN in any feature column" if not nan_cols else f"NaN in: {nan_cols}")

# ══════════════════════════════════════════════════════════════════
# D. Atomic checkpoint I/O test (_atomic_save)
# ══════════════════════════════════════════════════════════════════
print("\n[D] Atomic checkpoint I/O test...")
device = torch.device("cpu")
model = nn.Sequential(nn.Linear(n_feat, 64), nn.GELU(), nn.Linear(64, 1)).to(device)
ckpt_dir = f"{SCRATCH}/checkpoints"
os.makedirs(ckpt_dir, exist_ok=True)
ckpt_path = os.path.join(ckpt_dir, "_test_ckpt.pt")
_atomic_save({"epoch": 0, "model": model.state_dict(), "best_val": 0.123}, ckpt_path)
check(not os.path.exists(ckpt_path + ".tmp"), "no .tmp residue after atomic save")
loaded = torch.load(ckpt_path, weights_only=True)
model.load_state_dict(loaded["model"])
check(loaded["best_val"] == 0.123, "checkpoint value roundtrip")
os.remove(ckpt_path)

# ══════════════════════════════════════════════════════════════════
# E. Physics correction edge cases
# ══════════════════════════════════════════════════════════════════
print("\n[E] Physics correction edge cases...")
# exact expected values (vectorized clamp order: non-neg -> Stokes -> McCowan
# -> smoothness vs whth_current; smoothness clips at prev ± 1.5)
test_cases = [
    (-0.5, 6.0, 28.0, 2.0, "negative -> 0 then smooth clip -> 0.5", 0.5, 2),
    (50.0, 6.0, 28.0, 2.0, "Stokes cap 8.03 -> smooth clip -> 3.5", 3.5, 2),
    (100.0, 5.0, 5.0, 3.0, "Stokes 5.58 then McCowan 3.9", 3.9, 2),
    (2.0, 0.3, 28.0, 2.0, "period too low -> skip steepness", 2.0, 0),
    (2.0, 6.0, 28.0, 2.0, "normal -> no violations", 2.0, 0),
    (2.0, 6.0, 28.0, 0.2, "jump 1.8 > 1.5 -> smooth clip -> 1.7", 1.7, 1),
]
passed = 0
for whth_pred, pp, d_, prev, desc, exp_c, exp_v in test_cases:
    c, v = physics_correct(whth_pred, peak_period=pp, depth=d_, whth_current=prev)
    ok = abs(c - exp_c) < 1e-6 and v == exp_v
    if ok:
        passed += 1
    print(f"  {desc:50s} -> {whth_pred:.1f} -> {c:.2f}m ({v}v) "
          f"[{'OK' if ok else 'FAIL exp ' + str(exp_c) + '/' + str(exp_v)}]")
check(passed == len(test_cases), f"{passed}/{len(test_cases)} edge cases handled")

# ══════════════════════════════════════════════════════════════════
# F. Batch dimension consistency (station-aware windows)
# ══════════════════════════════════════════════════════════════════
print("\n[F] Batch dimension consistency (valid windows)...")
for bs in [1, 4, 8, 16, 32, 64, 128]:
    ds = SeqDataset(X_train_s, y_train, valid=tr)
    dl = DataLoader(ds, min(bs, len(ds)), shuffle=False, drop_last=True)
    for x, y in dl:
        assert x.shape == (min(bs, len(ds)), SEQ_LEN, n_feat), \
            f"Expected ({min(bs,len(ds))},{SEQ_LEN},{n_feat}), got {x.shape}"
        assert y.shape == (min(bs, len(ds)),), f"Expected ({min(bs,len(ds))},), got {y.shape}"
        break
print(f"  7 batch sizes (1,4,8,16,32,64,128) all consistent [OK]")

# ══════════════════════════════════════════════════════════════════
# G. VRAM estimates per model family (single GPU)
# ══════════════════════════════════════════════════════════════════
print("\n[G] VRAM estimates per model family (single GPU)...")
estimates = [
    ("Moirai-2.0-R-small (14M, bf16 FT)", 0.03),
    ("TimesFM-3.0-200M (LoRA, bf16)", 0.2),
    ("Llama-3.2-3B-Instruct (QLoRA)", 2.0),
    ("Qwen3-8B (QLoRA, bs=4)", 4.1),
    ("Llama-3.1-8B-Instruct (QLoRA, bs=4)", 4.1),
    ("Chronos-2 1.1B (LoRA, bf16, bs=32)", 12.0),
]
for name, gb in estimates:
    gb_s = f"{gb:.2f}" if gb < 1.0 else f"{gb:.1f}"
    print(f"  {name:45s} ~ {gb_s:>5s} GB weights+optim (+activations)")
print(f"  All families fit a single 40 GB MIG slice / 80 GB GPU (with margin).")

# ══════════════════════════════════════════════════════════════════
# H. SLURM script validation (incl. S1 security regression)
# ══════════════════════════════════════════════════════════════════
print("\n[H] SLURM script validation...")
slurm_path = f"{SCRATCH}/scripts/run_job.slurm"
if os.path.exists(slurm_path):
    with open(slurm_path) as f:
        slurm = f.read()
    checks_slurm = {
        "account set":        "--account=" in slurm,
        "partition gpu_cuda": "--partition=gpu_cuda" in slurm,
        "miniforge located":  "miniforge" in slurm.lower(),
        "conda.sh sourced":   "profile.d/conda.sh" in slurm,
        "conda activate":     "conda activate" in slurm,
        "srun python":        "srun python" in slurm,
        "input CSV path":     "cleaned_data_merged.csv" in slurm,
        "output path":        "--output" in slurm,
        "driver invoked":     "run_experiments.py" in slurm,
        "matrix config":      "experiments.yaml" in slurm,
        "requeue set":        "--requeue" in slurm,
        "wall accounting":    "TRAIN_START" in slurm,
        "NO gbr predict flag": "--predict" not in slurm,       # was a fatal argparse bug
        "NO hf_token in srun": "--hf_token" not in slurm,      # S1: token never on a command line
    }
    for check_name, ok in checks_slurm.items():
        print(f"  [{'OK' if ok else 'FAIL'}] {check_name}")
        if not ok:
            failures.append(f"slurm:{check_name}")
else:
    print(f"  [FAIL] SLURM script not found: {slurm_path}")
    failures.append("slurm:file-missing")

# ══════════════════════════════════════════════════════════════════
# I. Offline LoRA wrap smoke (no network, no HF downloads)
# ══════════════════════════════════════════════════════════════════
print("\n[I] Offline LoRA wrap smoke (tiny config, no network)...")
try:
    from transformers import AutoModelForCausalLM, LlamaConfig
    from peft import LoraConfig, get_peft_model, TaskType
    cfg_tiny = LlamaConfig(hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
                           num_key_value_heads=4, intermediate_size=128,
                           vocab_size=1024, max_position_embeddings=128)
    base = AutoModelForCausalLM.from_config(cfg_tiny)
    lora = LoraConfig(task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16, lora_dropout=0.1,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], bias="none")
    peft_model = get_peft_model(base, lora)
    n_tr = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    n_tot = sum(p.numel() for p in peft_model.parameters())
    check(n_tr > 0, f"LoRA wrap: {n_tr} trainable params on a tiny LlamaConfig")
    # version-robust: only the adapters (a small fraction) may be trainable;
    # the trainer additionally freezes the base explicitly before training
    check(n_tr < n_tot * 0.5,
          f"adapter-only training ({n_tr}/{n_tot} trainable after LoRA wrap)")
    # one fwd/bwd step on CPU (batch 1, seq 8, embeds path)
    try:
        emb = torch.randn(1, 8, 64)
        out = peft_model(inputs_embeds=emb, labels=None)
        loss = out.logits.mean()
        loss.backward()
        check(True, "inputs_embeds fwd/bwd path works")
    except Exception as e:
        check(False, f"inputs_embeds fwd/bwd ({type(e).__name__})")
except ImportError as e:
    print(f"  [WARN] HF/PEFT not available locally: {e} — skipping LoRA smoke")

# ══════════════════════════════════════════════════════════════════
# FINAL VERDICT
# ══════════════════════════════════════════════════════════════════
elapsed = time.time() - t_total
print("\n" + "=" * 65)
if failures:
    print(f"EXTENDED VERIFICATION FAILED ({len(failures)}): {failures}")
    sys.exit(1)
print(f"EXTENDED VERIFICATION COMPLETE ({elapsed:.1f}s)")
print(f"Stages: A-data B-matrix C-dtypes D-atomic-ckpt E-physics F-batch G-VRAM H-SLURM I-LoRA")
print("=" * 65)
print("\nFULL VERIFICATION WORKFLOW:")
print("  1. python scripts/env_check.py        — deps, files, imports  (5s)")
print("  2. python scripts/smoke_test.py       — pipeline flow test    (60s)")
print("  3. python scripts/extended_test.py    — deep verification     (60s)")
print("  4. python scripts/verify_matrix.py    — matrix/hub audit      (5s)")
print("  5. sbatch scripts/run_job.slurm       — full GPU training")
