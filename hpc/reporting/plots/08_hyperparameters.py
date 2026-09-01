#!/usr/bin/env python3
"""
08_hyperparameters.py — hyperparameter analysis: parallel coordinates,
fANOVA-style importance, response surfaces, convergence curves,
learning-rate sensitivity.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_core import figure            # noqa: E402
import data_access as da                  # noqa: E402


def _search_results(ctx, n=12000):
    """Run a small reproducible RandomizedSearchCV and return cv_results."""
    _df, _s, feats_df, feat_cols, _w, _b = da.load_pipeline_view(ctx.cfg)
    feats = feats_df.tail(n)
    X = feats[feat_cols].values.astype(np.float32)
    y = feats["WHTH_target"].values.astype(np.float32)
    param_dist = {"n_estimators": [100, 200, 400], "max_depth": [3, 4, 5, 7],
                  "learning_rate": [0.01, 0.03, 0.05], "subsample": [0.7, 0.8, 1.0],
                  "min_samples_leaf": [5, 10, 20]}
    search = RandomizedSearchCV(GradientBoostingRegressor(random_state=42),
                                param_dist, n_iter=20,
                                cv=TimeSeriesSplit(n_splits=3),
                                scoring="neg_root_mean_squared_error",
                                n_jobs=-1, random_state=42)
    search.fit(X, y)
    return search.cv_results_, feat_cols


@figure("08_hyperparameters", "parallel_coordinates", "Parallel coordinates over the hyperparameter search (colored by CV RMSE).")
def parallel_coords(ctx):
    cv, _ = _search_results(ctx, n=10000)
    d = pd.DataFrame(cv)
    cols = ["param_n_estimators", "param_max_depth", "param_learning_rate",
            "param_subsample", "param_min_samples_leaf"]
    d = d[cols + ["mean_test_score"]].astype(float).dropna()
    d["rmse"] = -d["mean_test_score"]
    # normalize for the plot
    from pandas.plotting import parallel_coordinates
    dd = d[cols].copy()
    dd["CV RMSE"] = d["rmse"]
    dd["_rank"] = dd["CV RMSE"].rank()
    norm = dd.copy()
    for c in cols + ["CV RMSE"]:
        norm[c] = (norm[c] - norm[c].min()) / (norm[c].max() - norm[c].min())
    norm["class"] = pd.qcut(norm["CV RMSE"], 5, labels=False)
    parallel_coordinates(norm[cols + ["CV RMSE", "class"]], "class",
                         colormap="viridis", ax=ctx.ax)
    ctx.ax.set_title("Hyperparameter search: parallel coordinates (normalized)")
    ctx.ax.legend().remove()


@figure("08_hyperparameters", "hyperparam_importance", "Hyperparameter importance: CV RMSE spread per parameter.")
def hyper_importance(ctx):
    cv, _ = _search_results(ctx, n=10000)
    d = pd.DataFrame(cv)
    d["rmse"] = -d["mean_test_score"]
    rows = []
    for c in ["n_estimators", "max_depth", "learning_rate", "subsample",
              "min_samples_leaf"]:
        g = d.groupby(f"param_{c}")["rmse"].mean()
        rows.append({"parameter": c, "spread": float(g.max() - g.min()),
                     "best": str(g.idxmin())})
    dd = pd.DataFrame(rows).sort_values("spread", ascending=False)
    ctx.ax.barh(dd["parameter"], dd["spread"], color="#1f77b4")
    for i, r in dd.iterrows():
        ctx.ax.text(r["spread"] + 0.0005, i, f"best={r['best']}", va="center",
                    fontsize=8)
    ctx.ax.set_xlabel("CV RMSE spread (m)")
    ctx.ax.set_title("Hyperparameter importance (fANOVA-style, mean RMSE spread)")


@figure("08_hyperparameters", "response_surface", "Response surface: n_estimators x max_depth -> CV RMSE.")
def response_surface(ctx):
    cv, _ = _search_results(ctx, n=10000)
    d = pd.DataFrame(cv)
    d["rmse"] = -d["mean_test_score"]
    piv = d.pivot_table(index="param_max_depth", columns="param_n_estimators",
                        values="rmse", aggfunc="mean")
    sns.heatmap(piv, annot=True, fmt=".4f", cmap="viridis_r", ax=ctx.ax)
    ctx.ax.set_xlabel("n_estimators"); ctx.ax.set_ylabel("max_depth")
    ctx.ax.set_title("Response surface: mean CV RMSE")


@figure("08_hyperparameters", "convergence_curve", "Convergence: CV RMSE vs n_estimators (all else fixed).")
def convergence(ctx):
    cv, _ = _search_results(ctx, n=10000)
    d = pd.DataFrame(cv)
    d["rmse"] = -d["mean_test_score"]
    g = d.groupby("param_n_estimators")["rmse"].agg(["mean", "min"])
    ctx.ax.plot(g.index, g["mean"], "o-", color="#1f77b4", label="mean CV RMSE")
    ctx.ax.plot(g.index, g["min"], "s--", color="#d62728", label="best CV RMSE")
    ctx.ax.set_xlabel("n_estimators"); ctx.ax.set_ylabel("CV RMSE (m)")
    ctx.ax.set_title("Convergence vs ensemble size")
    ctx.ax.legend()


@figure("08_hyperparameters", "lr_sensitivity", "Learning-rate sensitivity (GBR, mean CV RMSE).")
def lr_sensitivity(ctx):
    cv, _ = _search_results(ctx, n=10000)
    d = pd.DataFrame(cv)
    d["rmse"] = -d["mean_test_score"]
    g = d.groupby("param_learning_rate")["rmse"].mean()
    ctx.ax.semilogx(g.index, g.values, "o-", color="#2ca02c")
    ctx.ax.set_xlabel("learning_rate"); ctx.ax.set_ylabel("mean CV RMSE (m)")
    ctx.ax.set_title("GBR learning-rate sensitivity")
    ctx.ax.grid(True)
