#!/usr/bin/env python3
"""
05_comparison.py — model comparison & benchmarking: bootstrap-CI leaderboard,
win/loss matrix, radar chart, trade-off scatter, bias-variance decomposition,
scaling curve, compute Pareto front.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, r2_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_core import figure            # noqa: E402
import data_access as da                  # noqa: E402
from _common import (MODEL_COLORS, SHORT_COLORS, model_name_short,
                     bootstrap_ci)  # noqa: E402


def _all_preds(ctx):
    out = {}
    for key in ["gbr", "fpt", "llama"]:
        p = da.load_predictions(ctx.cfg, key)
        if p is not None and len(p):
            out[key] = p
    return out


@figure("05_comparison", "leaderboard_bootstrap", "Leaderboard with 95% paired-bootstrap CIs.")
def leaderboard(ctx):
    ps = _all_preds(ctx)
    if not ps:
        ctx.ax.text(0.5, 0.5, "no model predictions available", ha="center")
        return
    names, rmses, lows, highs = [], [], [], []
    for key, p in ps.items():
        err = (p["WHTH_actual"] - p["WHTH_pred_corrected"]).to_numpy()
        sq = err ** 2
        # Bootstrap the MEAN SQUARED ERROR, then take sqrt: the CI bounds then
        # always bracket the RMSE (never negative yerr).
        lo_mse, hi_mse = bootstrap_ci(sq)
        lo, hi = float(np.sqrt(max(lo_mse, 0.0))), float(np.sqrt(hi_mse))
        names.append(model_name_short(key))
        rmses.append(np.sqrt(sq.mean()))
        lows.append(lo); highs.append(hi)
    x = np.arange(len(names))
    ctx.ax.bar(x, rmses, yerr=[np.array(rmses) - np.array(lows),
                               np.array(highs) - np.array(rmses)],
               capsize=5, color=[SHORT_COLORS[k] for k in ps], alpha=0.85)
    ctx.ax.set_xticks(x, names)
    ctx.ax.set_ylabel("RMSE (m)")
    ctx.ax.set_title("Leaderboard with 95% paired-bootstrap CIs (1,000 resamples)")
    for i, r in enumerate(rmses):
        ctx.ax.text(i, r + 0.002, f"{r:.4f}", ha="center", fontsize=8)


@figure("05_comparison", "win_loss_matrix", "Pairwise win matrix: fraction of paired samples where row beats column.")
def win_loss(ctx):
    ps = _all_preds(ctx)
    keys = list(ps)
    if len(keys) < 2:
        ctx.ax.text(0.5, 0.5, "need >= 2 models", ha="center")
        return
    n = len(keys)
    W = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                W[i, j] = 0.5
                continue
            ei = (ps[keys[i]]["WHTH_actual"] - ps[keys[i]]["WHTH_pred_corrected"]).to_numpy()
            ej = (ps[keys[j]]["WHTH_actual"] - ps[keys[j]]["WHTH_pred_corrected"]).to_numpy()
            m = min(len(ei), len(ej))
            W[i, j] = float((np.abs(ei[:m]) < np.abs(ej[:m])).mean())
    sns.heatmap(pd.DataFrame(W, index=[model_name_short(k) for k in keys],
                             columns=[model_name_short(k) for k in keys]),
                annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, ax=ctx.ax)
    ctx.ax.set_title("Win matrix: P(|err row| < |err col|) on paired samples")


@figure("05_comparison", "radar_chart", "Radar chart: RMSE, R², bias, MAE, peak-error skill.")
def radar(ctx):
    ps = _all_preds(ctx)
    if not ps:
        ctx.ax.text(0.5, 0.5, "no models", ha="center")
        return
    metrics = []
    names = []
    for key, p in ps.items():
        a = p["WHTH_actual"].to_numpy()
        c = p["WHTH_pred_corrected"].to_numpy()
        err = a - c
        names.append(model_name_short(key))
        rmse = float(np.sqrt(mean_squared_error(a, c)))
        r2 = float(max(0, r2_score(a, c)))
        mae = float(np.abs(err).mean())
        bias = float(np.abs(err.mean()))
        peak = float(np.sqrt(mean_squared_error(a[a > np.quantile(a, 0.95)],
                                                c[a > np.quantile(a, 0.95)])))
        metrics.append([rmse, r2, mae, bias, peak])
    M = np.array(metrics)
    # normalize each metric to [0,1] (lower better for all except r2 -> invert r2)
    norm = (M - M.min(axis=0)) / (M.max(axis=0) - M.min(axis=0) + 1e-9)
    norm[:, 1] = 1 - norm[:, 1]
    labels = ["RMSE", "R² (inv)", "MAE", "|bias|", "RMSE@top5%"]
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]
    ax = plt.subplot(111, projection="polar")
    for i, name in enumerate(names):
        vals = norm[i].tolist() + norm[i][:1].tolist()
        ax.plot(angles, vals, label=name, color=SHORT_COLORS[list(ps)[i]])
        ax.fill(angles, vals, alpha=0.1, color=SHORT_COLORS[list(ps)[i]])
    ax.set_xticks(angles[:-1], labels)
    ax.set_title("Model comparison radar (normalized; lower = better)")
    ax.legend(loc="lower right", fontsize=7)
    ctx.fig = ax.figure
    ctx.ax = ax


@figure("05_comparison", "tradeoff_scatter", "Trade-off: R² vs training wall-time (bubble = model params).")
def tradeoff(ctx):
    r = da.load_results(ctx.cfg)
    if not r:
        ctx.ax.text(0.5, 0.5, "no results.json", ha="center")
        return
    rows = []
    for k in ["Persistence", "FastPatchTransformer", "GradientBoosting",
              "Llama-3.1-8B+LoRA"]:
        if k in r and isinstance(r[k], dict):
            rows.append({"model": model_name_short(k), "r2": r[k]["r2"],
                         "rmse": r[k]["rmse"]})
    if not rows:
        ctx.ax.text(0.5, 0.5, "no model metrics in results.json", ha="center")
        return
    d = pd.DataFrame(rows)
    ctx.ax.scatter(d["rmse"], d["r2"], s=120,
                   c=[MODEL_COLORS.get(k, "#333") for k in d["model"]])
    for i, row in d.iterrows():
        ctx.ax.annotate(row["model"], (row["rmse"], row["r2"]),
                        xytext=(5, 5), textcoords="offset points", fontsize=8)
    ctx.ax.set_xlabel("RMSE (m)"); ctx.ax.set_ylabel("R²")
    ctx.ax.set_title("Accuracy trade-off: R² vs RMSE (test set)")


@figure("05_comparison", "bias_variance", "Bias-variance decomposition of GBR (subsample estimates).")
def bias_variance(ctx):
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.preprocessing import StandardScaler
    _df, _s, feats_df, feat_cols, _w, _b = da.load_pipeline_view(ctx.cfg)
    feats = feats_df.tail(15000)
    X = feats[feat_cols].values.astype(np.float32)
    y = feats["WHTH_target"].values.astype(np.float32)
    split = int(0.8 * len(X))
    Xtr, Xte, ytr, yte = X[:split], X[split:], y[:split], y[split:]
    sc = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
    sizes = [0.2, 0.35, 0.5, 0.7, 1.0]
    bias2s, vars_, tots = [], [], []
    rng = np.random.default_rng(42)
    for frac in sizes:
        idx = rng.choice(len(Xtr_s), int(frac * len(Xtr_s)), replace=False)
        preds = []
        for _ in range(15):
            m = GradientBoostingRegressor(n_estimators=80, max_depth=4,
                                          subsample=0.7, random_state=int(rng.integers(9999)))
            m.fit(Xtr_s[idx], ytr[idx])
            preds.append(m.predict(Xte_s))
        P = np.array(preds)
        mean_p = P.mean(axis=0)
        bias2 = float(np.mean((yte - mean_p) ** 2))
        var = float(np.mean(np.var(P, axis=0)))
        tot = float(np.mean((yte[None, :] - P) ** 2))
        bias2s.append(bias2); vars_.append(var); tots.append(tot)
    ctx.ax.plot(sizes, bias2s, "o-", label="bias²")
    ctx.ax.plot(sizes, vars_, "s-", label="variance")
    ctx.ax.plot(sizes, tots, "d-", label="total error")
    ctx.ax.set_xlabel("training-set fraction")
    ctx.ax.set_ylabel("MSE")
    ctx.ax.set_title("GBR bias-variance decomposition (15-member ensembles)")
    ctx.ax.legend()


@figure("05_comparison", "scaling_curve", "Scaling curve: GBR test R² vs n_estimators.")
def scaling_curve(ctx):
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.preprocessing import StandardScaler
    _df, _s, feats_df, feat_cols, _w, _b = da.load_pipeline_view(ctx.cfg)
    feats = feats_df.tail(12000)
    X = feats[feat_cols].values.astype(np.float32)
    y = feats["WHTH_target"].values.astype(np.float32)
    split = int(0.8 * len(X))
    sc = StandardScaler().fit(X[:split])
    Xs = sc.transform(X)
    ns, r2s = [], []
    for n in [10, 25, 50, 100, 200, 400, 800]:
        m = GradientBoostingRegressor(n_estimators=n, max_depth=4, random_state=42)
        m.fit(Xs[:split], y[:split])
        ns.append(n); r2s.append(r2_score(y[split:], m.predict(Xs[split:])))
    ctx.ax.semilogx(ns, r2s, "o-", color="#2ca02c")
    ctx.ax.set_xlabel("n_estimators"); ctx.ax.set_ylabel("test R²")
    ctx.ax.set_title("GBR scaling: capacity vs accuracy")
    ctx.ax.grid(True)


@figure("05_comparison", "compute_pareto", "Compute Pareto front: model size vs accuracy.")
def compute_pareto(ctx):
    r = da.load_results(ctx.cfg)
    if not r:
        ctx.ax.text(0.5, 0.5, "no results.json", ha="center")
        return
    rows = [
        ("Persistence", 0, 0.0),
        ("FastPatchTransformer", 0.6e6, r.get("FastPatchTransformer", {}).get("r2", np.nan)),
        ("GradientBoosting", 0.05e6, r.get("GradientBoosting", {}).get("r2", np.nan)),
        ("Llama-3.1-8B+LoRA", 8000e6, r.get("Llama-3.1-8B+LoRA", {}).get("r2", np.nan)),
    ]
    for name, params, r2 in rows:
        if np.isfinite(r2):
            ctx.ax.scatter(params, r2, s=90, label=name,
                           color=MODEL_COLORS.get(name.replace("Llama-3.1-8B+LoRA",
                                                               "Llama-3.1-8B+LoRA"), "#333"))
    ctx.ax.set_xscale("log")
    ctx.ax.set_xlabel("trainable parameters (log)")
    ctx.ax.set_ylabel("test R²")
    ctx.ax.set_title("Compute Pareto: is the 8B model worth it?")
    ctx.ax.legend(fontsize=8)
