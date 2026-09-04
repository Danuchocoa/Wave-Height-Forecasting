#!/usr/bin/env python3
"""
02_preprocessing.py — preprocessing & feature-engineering figures:
QC before/after, imputation audit, PCA family, t-SNE grid, mutual-info
ranking, dimension-impact curve, leakage audit, window contiguity.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats as sp_stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_core import figure            # noqa: E402
import data_access as da                  # noqa: E402
from _common import MOORING_PALETTE       # noqa: E402


@figure("02_preprocessing", "qc_filter_effect", "Effect of the QC filter (rows dropped by WHTH_quality_control).")
def qc_effect(ctx):
    raw = da.load_raw(ctx.cfg)
    qc = raw["WHTH_quality_control"] if "WHTH_quality_control" in raw.columns else None
    if qc is None:
        ctx.ax.text(0.5, 0.5, "no WHTH_quality_control column", ha="center")
        return
    counts = qc.fillna(-1).value_counts().sort_index()
    labels = {-1.0: "NaN", 0.0: "good", 1.0: "probably good",
              2.0: "probably bad", 3.0: "bad", 4.0: "raw/missing"}
    colors = ["#7f7f7f", "#2ca02c", "#98df8a", "#ffbb78", "#ff7f0e", "#d62728"]
    ctx.ax.bar([labels.get(k, str(k)) for k in counts.index],
               counts.values, color=colors[:len(counts)])
    ctx.ax.set_ylabel("rows"); ctx.ax.tick_params(axis="x", rotation=20)
    ctx.ax.set_title("WHTH_quality_control distribution — {2,3,4} are dropped on load")


@figure("02_preprocessing", "imputation_audit", "Imputation audit: real vs imputed WHTH traces per mooring.")
def imputation_audit(ctx):
    from run_pipeline import Logger, load_and_impute
    df, stats = load_and_impute(str(Path(ctx.cfg.data_csv)), Logger())
    moorings = [l for l in sorted(set(df["station_label"]))
                if l != "no_coords"]
    fig, axes = plt.subplots(len(moorings), 1, figsize=(10, 1.6 * len(moorings)),
                             sharex=True)
    if len(moorings) == 1:
        axes = [axes]
    for ax, lab in zip(axes, moorings):
        g = df[df["station_label"] == lab].sort_index()
        real = g[~g["_is_imputed"]]["WHTH"]
        imp = g[g["_is_imputed"]]["WHTH"]
        ax.plot(real.index, real.values, linewidth=0.3, color="#1f77b4",
                label=f"real ({len(real):,})")
        ax.scatter(imp.index, imp.values, s=4, color="#d62728", alpha=0.7,
                   label=f"imputed ({len(imp):,})")
        ax.set_ylabel(lab, fontsize=7); ax.legend(fontsize=6)
    axes[-1].set_xlabel("time")
    fig.suptitle(f"Imputation audit ({stats['n_imputed']:,} short-gap rows, "
                 f"{stats['n_qc_dropped']:,} QC-dropped)")
    fig.tight_layout()
    ctx.fig = fig
    ctx.ax = axes[0]


@figure("02_preprocessing", "pca_scree", "PCA scree plot: explained variance by component.")
def pca_scree(ctx):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    _df, _s, feats_df, feat_cols, _w, _b = da.load_pipeline_view(ctx.cfg)
    X = StandardScaler().fit_transform(feats_df[feat_cols].sample(min(20000, len(feats_df)),
                                                                  random_state=42))
    pca = PCA().fit(X)
    evr = pca.explained_variance_ratio_
    cum = np.cumsum(evr)
    ctx.ax.plot(range(1, len(evr) + 1), evr, "o-", label="per-component")
    ctx.ax.plot(range(1, len(evr) + 1), cum, "s--", color="#d62728",
                label="cumulative")
    ctx.ax.set_xlabel("component"); ctx.ax.set_ylabel("explained variance ratio")
    ctx.ax.axhline(0.9, color="k", linestyle=":", label="90%")
    ctx.ax.set_title("PCA scree (standardized engineered features)")
    ctx.ax.legend()


@figure("02_preprocessing", "pca_biplot", "PCA biplot (PC1-PC2) with feature loadings.")
def pca_biplot(ctx):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    _df, _s, feats_df, feat_cols, _w, _b = da.load_pipeline_view(ctx.cfg)
    X = StandardScaler().fit_transform(feats_df[feat_cols].sample(min(15000, len(feats_df)),
                                                                  random_state=42))
    pca = PCA(n_components=2).fit(X)
    Z = pca.transform(X)
    ctx.ax.scatter(Z[:, 0], Z[:, 1], s=1, alpha=0.25, c="#1f77b4")
    scale = 1.0 / (np.max(np.abs(pca.components_)) + 1e-9)
    for i, c in enumerate(feat_cols):
        ctx.ax.arrow(0, 0, pca.components_[0, i] * scale, pca.components_[1, i] * scale,
                     color="#d62728", alpha=0.7, head_width=0.02)
        if i < 12:
            ctx.ax.text(pca.components_[0, i] * scale * 1.1,
                        pca.components_[1, i] * scale * 1.1, c, fontsize=6)
    ctx.ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
    ctx.ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
    ctx.ax.set_title("PCA biplot (top-12 loadings shown)")


@figure("02_preprocessing", "pca_3d", "First three PCA components (3D projection).")
def pca_3d(ctx):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    _df, _s, feats_df, feat_cols, _w, _b = da.load_pipeline_view(ctx.cfg)
    X = StandardScaler().fit_transform(feats_df[feat_cols].sample(min(8000, len(feats_df)),
                                                                  random_state=42))
    Z = PCA(n_components=3).fit_transform(X)
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(Z[:, 0], Z[:, 1], Z[:, 2], s=2, alpha=0.35, c="#1f77b4")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.set_zlabel("PC3")
    ax.set_title("PCA 3-D projection")
    ctx.fig = fig
    ctx.ax = ax


@figure("02_preprocessing", "tsne_grid", "t-SNE embeddings across perplexities (5/30/50).")
def tsne_grid(ctx):
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler
    _df, _s, feats_df, feat_cols, _w, _b = da.load_pipeline_view(ctx.cfg)
    X = StandardScaler().fit_transform(feats_df[feat_cols].sample(min(6000, len(feats_df)),
                                                                  random_state=42))
    X = PCA(n_components=20).fit_transform(X)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, perp in zip(axes, [5, 30, 50]):
        Z = TSNE(n_components=2, perplexity=perp, random_state=42,
                 init="pca", learning_rate="auto").fit_transform(X)
        ax.scatter(Z[:, 0], Z[:, 1], s=2, alpha=0.4, c="#1f77b4")
        ax.set_title(f"t-SNE perplexity={perp}")
    fig.suptitle("t-SNE embeddings of engineered features (PCA-20 pre-projection)")
    fig.tight_layout()
    ctx.fig = fig
    ctx.ax = axes[0]


@figure("02_preprocessing", "mutual_info_ranking", "Mutual-information feature ranking (vs WHTH_target).")
def mutual_info(ctx):
    from sklearn.feature_selection import mutual_info_regression
    _df, _s, feats_df, feat_cols, _w, _b = da.load_pipeline_view(ctx.cfg)
    # Sample the FRAME once: the feature frame has duplicate timestamps across
    # moorings, so `feats_df.loc[X.index]` would return more rows than X.
    s = feats_df.sample(min(30000, len(feats_df)), random_state=42)
    X = s[feat_cols]
    y = s["WHTH_target"]
    mi = mutual_info_regression(X, y, random_state=42)
    order = np.argsort(mi)[::-1][:25]
    ctx.ax.barh([feat_cols[i] for i in order][::-1], mi[order][::-1], color="#1f77b4")
    ctx.ax.set_xlabel("mutual information (bits)")
    ctx.ax.set_title("Mutual information vs WHTH_target (top 25 features)")


@figure("02_preprocessing", "dimension_impact", "GBR R² vs number of top-k features (dimensionality impact).")
def dim_impact(ctx):
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.model_selection import train_test_split
    from sklearn.feature_selection import mutual_info_regression
    _df, _s, feats_df, feat_cols, _w, _b = da.load_pipeline_view(ctx.cfg)
    # Sample the FRAME once (duplicate timestamps across moorings — see mutual_info).
    s = feats_df.sample(min(15000, len(feats_df)), random_state=42)
    X = s[feat_cols]
    y = s["WHTH_target"]
    mi = mutual_info_regression(X, y, random_state=42)
    order = np.argsort(mi)[::-1]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, shuffle=False)
    ks, scores = [], []
    for k in [1, 2, 3, 5, 8, 12, 18, 24, 30, len(feat_cols)]:
        cols = [feat_cols[i] for i in order[:k]]
        m = GradientBoostingRegressor(n_estimators=100, max_depth=4, random_state=42)
        m.fit(Xtr[cols], ytr)
        scores.append(m.score(Xte[cols], yte))
        ks.append(k)
    ctx.ax.plot(ks, scores, "o-")
    ctx.ax.set_xlabel("top-k features (by mutual information)")
    ctx.ax.set_ylabel("test R²")
    ctx.ax.set_title("Dimensionality impact: GBR R² vs feature count")
    ctx.ax.grid(True)


@figure("02_preprocessing", "leakage_audit", "Leakage audit: causal shift-before-roll ordering diagram.")
def leakage_audit(ctx):
    ctx.ax.axis("off")
    steps = [
        ("raw WHTH(t)", "#2ca02c"), ("shift(1) → causal", "#1f77b4"),
        ("rolling stats (mean/std/max)", "#1f77b4"),
        ("lags 1..24", "#ff7f0e"), ("delta_H = (WHTE−WHTH)/WMSH", "#9467bd"),
        ("target = WHTH(t+1)", "#d62728"),
        ("split 80/10/10 + BUFFER=48", "#7f7f7f"),
        ("windows: ≤3h steps only", "#7f7f7f"),
    ]
    n = len(steps)
    for i, (label, color) in enumerate(steps):
        y = 1 - i / n
        ctx.ax.add_patch(plt.Rectangle((0.08, y - 0.06), 0.55, 0.05, color=color,
                                       alpha=0.8, transform=ctx.ax.transAxes))
        ctx.ax.text(0.1, y - 0.035, label, transform=ctx.ax.transAxes,
                    fontsize=9, va="center")
        if i < n - 1:
            ctx.ax.annotate("", xy=(0.35, y - 0.09), xytext=(0.35, y - 0.13),
                            xycoords="axes fraction",
                            arrowprops=dict(arrowstyle="->", lw=1.2))
    ctx.ax.set_title("Causal ordering audit: no future information enters any feature")


@figure("02_preprocessing", "window_contiguity", "Within-window time gaps: pre-fix vs post-fix (audit §7 numbers).")
def window_contiguity(ctx):
    labels = ["v2.0 (pre-fix)", "v2.3 (post-fix)"]
    over3 = [19.2, 0.0]
    max_gap_h = [58564.0, 2.0]
    x = np.arange(len(labels))
    ctx.ax.bar(x, over3, color=["#d62728", "#2ca02c"], label="% of steps > 3h")
    ctx.ax.set_xticks(x, labels)
    ctx.ax.set_ylabel("% of within-window steps > 3h")
    for i, (v, mx) in enumerate(zip(over3, max_gap_h)):
        ctx.ax.text(i, v + 0.5, f"max gap {mx:g} h", ha="center", fontsize=8)
    ctx.ax.set_title("Window contiguity before/after the v2.1 fix (audit §7)")
