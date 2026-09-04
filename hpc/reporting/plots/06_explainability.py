#!/usr/bin/env python3
"""
06_explainability.py — permutation importance, PDP/ICE, OAT tornado,
built-in importances, FPT patch-pooling weights, surrogate waterfall.
(shap is outside the allowed stack — see report README.)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_core import figure            # noqa: E402
import data_access as da                  # noqa: E402


def _gbr_and_data(ctx, n=12000):
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.preprocessing import StandardScaler
    import joblib
    ckpt = Path(ctx.cfg.checkpoint_dir if hasattr(ctx.cfg, "checkpoint_dir")
                else ctx.cfg.results_dir) / "gbr_model.pkl"
    _df, _s, feats_df, feat_cols, _w, _b = da.load_pipeline_view(ctx.cfg)
    feats = feats_df.tail(n)
    X = feats[feat_cols].values.astype(np.float32)
    y = feats["WHTH_target"].values.astype(np.float32)
    if ckpt.exists():
        ck = joblib.load(ckpt)
        model = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    else:
        model = GradientBoostingRegressor(n_estimators=200, max_depth=4, random_state=42)
        model.fit(X, y)
    return model, X, y, feat_cols


@figure("06_explainability", "permutation_importance", "Permutation importance (sklearn, 10 repeats) with std error bars.")
def perm_importance(ctx):
    from sklearn.inspection import permutation_importance
    model, X, y, feat_cols = _gbr_and_data(ctx, n=8000)
    r = permutation_importance(model, X, y, n_repeats=10, random_state=42,
                               scoring="neg_mean_squared_error", n_jobs=-1)
    order = np.argsort(r.importances_mean)[::-1][:20]
    ctx.ax.barh([feat_cols[i] for i in order][::-1],
                r.importances_mean[order][::-1],
                xerr=r.importances_std[order][::-1], color="#1f77b4")
    ctx.ax.set_xlabel("MSE increase after permutation")
    ctx.ax.set_title("Permutation importance (top 20)")


@figure("06_explainability", "pdp_top_features", "Partial dependence of the 6 most important features.")
def pdp(ctx):
    from sklearn.inspection import PartialDependenceDisplay
    model, X, y, feat_cols = _gbr_and_data(ctx, n=8000)
    from sklearn.inspection import permutation_importance
    r = permutation_importance(model, X, y, n_repeats=5, random_state=42,
                               scoring="neg_mean_squared_error")
    top = [feat_cols[i] for i in np.argsort(r.importances_mean)[::-1][:6]]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    PartialDependenceDisplay.from_estimator(model, X, top, feature_names=feat_cols,
                                            ax=axes, grid_resolution=30)
    fig.tight_layout()
    ctx.fig = fig
    ctx.ax = axes[0, 0]


@figure("06_explainability", "ice_top3", "Individual conditional expectation curves (top-3 features).")
def ice(ctx):
    from sklearn.inspection import PartialDependenceDisplay
    model, X, y, feat_cols = _gbr_and_data(ctx, n=6000)
    from sklearn.inspection import permutation_importance
    r = permutation_importance(model, X, y, n_repeats=5, random_state=42,
                               scoring="neg_mean_squared_error")
    top = [feat_cols[i] for i in np.argsort(r.importances_mean)[::-1][:3]]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    PartialDependenceDisplay.from_estimator(model, X, top, feature_names=feat_cols,
                                            ax=axes, kind="both",
                                            grid_resolution=25, subsample=300)
    fig.tight_layout()
    ctx.fig = fig
    ctx.ax = axes[0]


@figure("06_explainability", "oat_tornado", "One-at-a-time sensitivity tornado (GBR).")
def oat_tornado(ctx):
    model, X, y, feat_cols = _gbr_and_data(ctx, n=6000)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    base = model.predict(mu[None, :])[0]
    rows = []
    for i, c in enumerate(feat_cols):
        for sign in (1, -1):
            x = mu.copy()
            x[i] += sign * sd[i]
            rows.append({"feature": c, "delta": float(model.predict(x[None, :])[0] - base)})
    d = pd.DataFrame(rows)
    order = d.groupby("feature")["delta"].apply(
        lambda s: s.abs().max()).sort_values().index
    d = d.groupby("feature")["delta"].agg(lo="min", hi="max").reindex(order)
    ypos = np.arange(len(d))
    ctx.ax.barh(ypos, d["hi"] - d["lo"], left=d["lo"], color="#1f77b4", alpha=0.8)
    ctx.ax.axvline(0, color="k", linewidth=0.8)
    ctx.ax.set_yticks(ypos, d.index, fontsize=7)
    ctx.ax.set_xlabel("Δ WHTH prediction (m) for ±1σ perturbation")
    ctx.ax.set_title("OAT sensitivity tornado (GBR)")


@figure("06_explainability", "builtin_importance", "GBR built-in feature importances (top 20).")
def builtin_imp(ctx):
    model, X, y, feat_cols = _gbr_and_data(ctx, n=6000)
    order = np.argsort(model.feature_importances_)[::-1][:20]
    ctx.ax.barh([feat_cols[i] for i in order][::-1],
                model.feature_importances_[order][::-1], color="#2ca02c")
    ctx.ax.set_xlabel("GBR impurity importance")
    ctx.ax.set_title("Built-in feature importances (top 20)")


@figure("06_explainability", "fpt_patch_pooling", "FPT learned patch-pooling weights (patch importance over the 4-day window).")
def fpt_pooling(ctx):
    import torch
    ckpt_path = Path(ctx.cfg.checkpoint_dir if hasattr(ctx.cfg, "checkpoint_dir")
                     else ctx.cfg.results_dir) / "fpt_best.pt"
    if not ckpt_path.exists():
        ctx.ax.text(0.5, 0.5, "no fpt_best.pt", ha="center")
        return
    ck = torch.load(ckpt_path, weights_only=True)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    w = sd.get("pool_w")
    if w is None:
        ctx.ax.text(0.5, 0.5, "no pool_w in checkpoint", ha="center")
        return
    w = torch.softmax(w.view(-1), dim=0).numpy()
    ctx.ax.bar(["day 1", "day 2", "day 3", "day 4"], w, color="#1f77b4")
    ctx.ax.set_ylabel("learned pooling weight")
    ctx.ax.set_title("FPT patch-pooling weights (which day matters most)")


@figure("06_explainability", "surrogate_waterfall", "Local surrogate waterfall: ridge contributions for one forecast.")
def surrogate_waterfall(ctx):
    from sklearn.linear_model import Ridge
    model, X, y, feat_cols = _gbr_and_data(ctx, n=6000)
    ridge = Ridge(alpha=1.0)
    ridge.fit(X, y)
    i = np.random.default_rng(42).integers(0, len(X))
    contrib = ridge.coef_ * X[i]
    base = ridge.intercept_
    order = np.argsort(np.abs(contrib))[::-1][:12]
    names = [feat_cols[j] for j in order]
    vals = contrib[order]
    ypos = np.arange(len(names))
    running = base + np.cumsum(np.concatenate([[0], vals[:-1]]))
    ctx.ax.barh(ypos, vals, left=running, color="#1f77b4", alpha=0.85)
    ctx.ax.set_yticks(ypos, names, fontsize=7)
    ctx.ax.set_xlabel("prediction contribution")
    ctx.ax.set_title(f"Surrogate (ridge) waterfall — forecast #{i} "
                     f"(pred {base + vals.sum():.3f} m)")
