#!/usr/bin/env python3
"""
run_pipeline.py — WHTH Prediction Pipeline for Bunya HPC

Adapted from WHTH_Prediction_Pipeline_Kaggle.ipynb for HPC deployment.
Removes Colab/Kaggle-specific code. Uses local /scratch paths.
Accepts CLI arguments for flexibility.

Usage:
  python run_pipeline.py --input /scratch/user/uqjdoe1/imos_wave/cleaned_data_merged.csv \
                          --output /scratch/user/uqjdoe1/imos_wave/outputs \
                          --model all

Requirements:
  - Conda env 'imos_wave' with PyTorch CUDA 12.4, transformers, peft, bitsandbytes
  - H100 GPU (3×80GB) via SLURM --gres=gpu:h100:3

Sources: UQ RCC hpc-docs (Bunya-User-Guide.md, conda-environment.md)
"""

import argparse, os, sys, time, json, math, gc, warnings
from pathlib import Path
from datetime import datetime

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

# =============================================================================
# DATA LOADING
# =============================================================================

def load_and_impute(data_path, log):
    t0 = time.time()
    log._log(f"Loading: {data_path}")
    df = pd.read_csv(data_path, low_memory=False, na_values=[""])
    df["TIME"] = pd.to_datetime(df["TIME"], errors="coerce")
    df = df.set_index("TIME").sort_index()
    log._log(f"Loaded: {len(df):,} records, {df.shape[1]} cols")

    # Find missing years
    missing = []
    for yr in range(2007, 2026):
        m = df.index.year == yr
        if m.sum() > 0 and df.loc[m, "WHTH"].notna().sum() == 0:
            missing.append(yr)

    if missing:
        log._log(f"Imputing missing years: {missing}")
        ref_mask = df.index.year.isin([2011, 2012, 2013, 2014])
        ref_whth = df[ref_mask]["WHTH"].dropna()
        monthly_mean = ref_whth.groupby(ref_whth.index.month).mean()
        monthly_std  = ref_whth.groupby(ref_whth.index.month).std().fillna(0.1)

        np.random.seed(42)
        rows = []
        for yr in missing:
            tr = pd.date_range(f"{yr}-01-01", f"{yr}-12-31 22:00:00", freq="2h",
                              tz="UTC" if df.index.tz else None)
            for ts in tr:
                m = ts.month
                mu = monthly_mean.get(m, 1.0)
                sig = monthly_std.get(m, 0.3)
                whth = max(0.03, np.random.normal(mu, sig * 0.6))
                rows.append({"TIME": ts, "WHTH": whth, "WWSH": whth * 0.75,
                             "SWSH": whth * 0.12, "WPPE": 4.5 + whth * 0.4,
                             "WPTH": 4.0 + whth * 0.3, "LATITUDE": -19.3,
                             "LONGITUDE": 147.62, "DEPTH": 28.0,
                             "_is_imputed": True})

        df["_is_imputed"] = False
        df_imp = pd.DataFrame(rows).set_index("TIME")
        for c in df.columns:
            if c not in df_imp.columns: df_imp[c] = np.nan
        df = pd.concat([df, df_imp[df.columns]]).sort_index()
        log._log(f"Imputed {len(df_imp):,} records")

    log.step("Data loading", time.time() - t0)
    return df

# =============================================================================
# FEATURE ENGINEERING
# =============================================================================

def engineer_features(df, log):
    t0 = time.time()
    log._log("Engineering features...")

    df = df.sort_index()
    whth_2h = df["WHTH"].resample("2h").mean()
    feats = df[[c for c in FEATURE_BASE if c in df.columns]].resample("2h").mean()

    # delta_H
    for v in ["WHTE", "WMSH"]:
        if v in df.columns and v not in feats.columns:
            feats[v] = df[v].resample("2h").mean()
    if "WHTE" in feats.columns and "WMSH" in feats.columns:
        wmsh_s = feats["WMSH"].clip(lower=EPS)
        feats["delta_H"] = ((feats["WHTE"] - whth_2h.reindex(feats.index)) / wmsh_s).clip(-0.5, 2.0)
        feats = feats.drop(columns=["WHTE", "WMSH"], errors="ignore")
    else:
        feats["delta_H"] = 0.3077

    # Direction sin/cos
    for dv in DIR_VARS:
        if dv in df.columns:
            s = df[dv].resample("2h").mean()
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
    feats = feats.dropna()

    feat_cols = [c for c in feats.columns if c != "WHTH_target"]
    log._log(f"Features: {len(feat_cols)}, Samples: {len(feats):,}")
    log.step("Feature engineering", time.time() - t0)
    return feats, feat_cols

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
    def __init__(self, X, y, L=48, H=1): self.X=X; self.y=y; self.L=L; self.H=H
    def __len__(self): return max(0, len(self.X)-self.L-self.H+1)
    def __getitem__(self, i):
        return (torch.tensor(self.X[i:i+self.L], dtype=torch.float32),
                torch.tensor(self.y[i+self.L+self.H-1], dtype=torch.float32))

def train_fpt(X_train_s, y_train, X_val_s, y_val, X_test_s, y_test, device, out_dir, log):
    BS=128; LR=1e-3; EP=80; PAT=10
    t_ds = SeqDataset(X_train_s, y_train); v_ds = SeqDataset(X_val_s, y_val)
    te_ds = SeqDataset(X_test_s, y_test)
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
    preds_c = np.array([physics_correct(p, whth_current=acts[max(0,i-1)])[0] for i, p in enumerate(preds)])

    rmse = np.sqrt(mean_squared_error(acts, preds_c)); r2 = r2_score(acts, preds_c)
    log._log(f"FPT: RMSE={rmse:.4f}m R2={r2:.4f}")
    clear_memory()
    return rmse, r2, hist

# =============================================================================
# MODEL: Gradient Boosting
# =============================================================================

def train_gbr(X_train_s, y_train, X_test_s, y_test, feat_cols, out_dir, log):
    param_dist = {"n_estimators":[300,500,700],"max_depth":[4,5,7],
                  "learning_rate":[0.01,0.03,0.05],"subsample":[0.7,0.8,1.0],"min_samples_leaf":[5,10,20]}
    gbr_base = GradientBoostingRegressor(random_state=42)
    search = RandomizedSearchCV(gbr_base, param_dist, n_iter=15, cv=3,
                                 scoring="neg_root_mean_squared_error", n_jobs=-1, random_state=42)
    search.fit(X_train_s, y_train)
    log._log(f"GBR best: {search.best_params_}")

    gbr = search.best_estimator_
    preds = gbr.predict(X_test_s)
    preds_c = np.array([physics_correct(p, whth_current=y_test[max(0,i-1)])[0] for i, p in enumerate(preds)])
    rmse = np.sqrt(mean_squared_error(y_test, preds_c)); r2 = r2_score(y_test, preds_c)
    log._log(f"GBR: RMSE={rmse:.4f}m R2={r2:.4f}")

    # Feature importance
    imp = pd.DataFrame({"feature": feat_cols, "importance": gbr.feature_importances_}).sort_values("importance", ascending=False)
    imp.to_csv(os.path.join(out_dir, "feature_importance.csv"), index=False)
    return rmse, r2

# =============================================================================
# MODEL: Llama-3.1-8B + QLoRA
# =============================================================================

def train_llama(X_train_s, y_train, X_val_s, y_val, X_test_s, y_test,
                device, out_dir, hf_token, log):
    try:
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
        pllama = PatchLlamaRegressor(llm, X_train_s.shape[1])

        # Move wrapper layers to the GPU (base Llama already pinned by device_map)
        # This was the CPU/cuda mismatch: proj/norm/head/pos_emb stayed on CPU
        pllama.proj = pllama.proj.to(device)
        pllama.norm = pllama.norm.to(device)
        pllama.head = pllama.head.to(device)
        pllama.pos_emb = torch.nn.Parameter(pllama.pos_emb.detach().to(device))
        log._log(f"PatchLlamaRegressor placed on {device}")

        # Training: ceiling 50, min 10 epochs, early stop (patience 5) only after min
        BS=4; EP_LLM=50; PAT_LLM=5; MIN_LLM=10
        t_ds=SeqDataset(X_train_s,y_train); v_ds=SeqDataset(X_val_s,y_val); te_ds=SeqDataset(X_test_s,y_test)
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
        preds2_c=np.array([physics_correct(p,whth_current=acts2[max(0,i-1)])[0] for i,p in enumerate(preds2)])
        rmse=np.sqrt(mean_squared_error(acts2,preds2_c)); r2=r2_score(acts2,preds2_c)
        log._log(f"LLAMA: RMSE={rmse:.4f}m R2={r2:.4f}")
        clear_memory()
        return rmse, r2

    except Exception as e:
        log._log(f"Llama FAILED: {e}")
        # Print the chained root cause (transformers wraps errors)
        cause = e.__cause__ or e.__context__
        if cause is not None:
            log._log(f"  Root cause: {type(cause).__name__}: {cause}")
        return float("nan"), float("nan")

# =============================================================================
# MAIN
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="WHTH Prediction Pipeline for Bunya HPC")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--checkpoint_dir", default=None)
    parser.add_argument("--model", default="all", choices=["all","fpt","gbr","llama"])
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
    if torch.cuda.is_available():
        LOG._log(f"GPU: {torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB)")

    # 1. Load & impute
    df = load_and_impute(args.input, LOG)

    # 2. Feature engineering
    feats_df, feat_cols = engineer_features(df, LOG)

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

    # Persistence baseline
    n_test = len(X_test_s) - SEQ_LEN - STEPS_AHEAD
    pp = y_test[SEQ_LEN-1:SEQ_LEN-1+n_test]
    aa = y_test[SEQ_LEN+STEPS_AHEAD-1:SEQ_LEN+STEPS_AHEAD-1+n_test]
    rmse_p = np.sqrt(mean_squared_error(aa, pp)); r2_p = r2_score(aa, pp)
    LOG._log(f"Persistence: RMSE={rmse_p:.4f}m R2={r2_p:.4f}")

    results = {"Persistence": (rmse_p, r2_p)}

    # 4. Train models
    if args.model in ("all", "fpt"):
        rmse, r2, hist = train_fpt(X_train_s, y_train, X_val_s, y_val, X_test_s, y_test, device, ckpt_dir, LOG)
        results["FastPatchTransformer"] = (rmse, r2)

    if args.model in ("all", "gbr"):
        rmse, r2 = train_gbr(X_train_s, y_train, X_test_s, y_test, feat_cols, args.output, LOG)
        results["GradientBoosting"] = (rmse, r2)

    if args.model in ("all", "llama"):
        rmse, r2 = train_llama(X_train_s, y_train, X_val_s, y_val, X_test_s, y_test,
                               device, ckpt_dir, args.hf_token, LOG)
        if not np.isnan(rmse):
            results["Llama-3.1-8B+LoRA"] = (rmse, r2)

    # 5. Save results
    LOG._log("="*60)
    LOG._log("FINAL RESULTS")
    LOG._log("="*60)
    for name, (rmse, r2) in results.items():
        LOG._log(f"  {name:30s} RMSE={rmse:.4f}m R2={r2:.4f}")

    with open(os.path.join(args.output, "results.json"), "w") as f:
        json.dump({k: {"rmse": float(v[0]), "r2": float(v[1])} for k, v in results.items()}, f, indent=2)
    LOG._log(f"Results saved: {os.path.join(args.output, 'results.json')}")
    LOG._log(f"Total session: {LOG.elapsed()}")
    LOG._log("PIPELINE COMPLETE")

if __name__ == "__main__":
    main()
