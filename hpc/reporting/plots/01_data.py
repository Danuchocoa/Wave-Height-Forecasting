#!/usr/bin/env python3
"""
01_data.py — Data exploration & quality figures.
Per-feature distributions, correlation matrices, missingness, outliers,
decomposition, ACF/PACF, drift, cadence regimes, wave roses, deployment Gantt.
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
from _common import (MOORING_PALETTE, mooring_color_map)  # noqa: E402


# ── per-feature distribution (hist + KDE) — registered per feature ──────────
def _register_feature_hists():
    from report_core import _REGISTRY, _CAPTIONS
    # deferred: features are known only after the pipeline view loads; we
    # register a single generic entry and expand lazily at generation time.
    pass


@figure("01_data", "feature_distributions", "Histogram + KDE of every engineered feature (35 total).")
def feature_distributions(ctx):
    feats_df, feat_cols = da.load_pipeline_view(ctx.cfg)[2], None
    _df, _s, feats_df, feat_cols, _w, _b = da.load_pipeline_view(ctx.cfg)
    n = len(feat_cols)
    cols = 6
    rows = int(np.ceil(n / cols))
    fig = plt.figure(figsize=(cols * 2.6, rows * 1.9))
    for i, c in enumerate(feat_cols):
        ax = fig.add_subplot(rows, cols, i + 1)
        s = feats_df[c].dropna()
        ax.hist(s, bins=40, density=True, color="#1f77b4", alpha=0.7)
        try:
            sns.kdeplot(s, ax=ax, color="#d62728", linewidth=1.2)
        except Exception:
            pass
        ax.set_title(c, fontsize=7)
        ax.tick_params(labelsize=5)
    fig.suptitle("Engineered feature distributions (post-pipeline)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    ctx.fig = fig
    ctx.ax = fig.axes[0]


@figure("01_data", "correlation_pearson", "Pearson correlation heatmap of engineered features.")
def corr_pearson(ctx):
    _df, _s, feats_df, feat_cols, _w, _b = da.load_pipeline_view(ctx.cfg)
    C = feats_df[feat_cols].corr(method="pearson")
    sns.heatmap(C, cmap="RdBu_r", center=0, vmin=-1, vmax=1,
                square=True, ax=ctx.ax, cbar_kws={"shrink": 0.7})
    ctx.ax.set_title("Pearson correlation (engineered features)")


@figure("01_data", "correlation_spearman", "Spearman rank correlation heatmap.")
def corr_spearman(ctx):
    _df, _s, feats_df, feat_cols, _w, _b = da.load_pipeline_view(ctx.cfg)
    C = feats_df[feat_cols].corr(method="spearman")
    sns.heatmap(C, cmap="RdBu_r", center=0, vmin=-1, vmax=1,
                square=True, ax=ctx.ax, cbar_kws={"shrink": 0.7})
    ctx.ax.set_title("Spearman rank correlation")


@figure("01_data", "correlation_kendall", "Kendall tau correlation heatmap.")
def corr_kendall(ctx):
    _df, _s, feats_df, feat_cols, _w, _b = da.load_pipeline_view(ctx.cfg)
    C = feats_df[feat_cols].corr(method="kendall")
    sns.heatmap(C, cmap="RdBu_r", center=0, vmin=-1, vmax=1,
                square=True, ax=ctx.ax, cbar_kws={"shrink": 0.7})
    ctx.ax.set_title("Kendall tau correlation")


@figure("01_data", "missing_data_matrix", "Missingness matrix: 82 raw columns x time.")
def missing_matrix(ctx):
    raw = da.load_raw(ctx.cfg)
    sample = raw.sample(min(8000, len(raw)), random_state=42).sort_index()
    M = sample.notna().astype(int)
    sns.heatmap(M, cmap=["#d62728", "#2ca02c"], cbar=False, ax=ctx.ax,
                yticklabels=False)
    ctx.ax.set_title(f"Missingness matrix (sampled {len(sample):,} rows; "
                     f"green=present, red=missing)")
    ctx.ax.set_ylabel("rows (time)")
    ctx.ax.set_xlabel("82 raw columns")


@figure("01_data", "outlier_zscore", "Outlier detection: |Z-score| of WHTH and WWSH.")
def outliers_zscore(ctx):
    raw = da.load_raw(ctx.cfg)
    for i, c in enumerate(["WHTH", "WWSH"]):
        s = raw[c].dropna()
        z = np.abs((s - s.mean()) / s.std())
        ctx.ax.hist(z, bins=60, alpha=0.6, label=c, density=True)
    ctx.ax.axvline(3, color="k", linestyle="--", label="|z| = 3")
    ctx.ax.set_xlabel("|Z-score|"); ctx.ax.set_ylabel("density")
    ctx.ax.set_title("Z-score outlier detection"); ctx.ax.legend()


@figure("01_data", "outlier_isolation_forest", "Isolation Forest anomaly scores (raw wave block).")
def outliers_iforest(ctx):
    from sklearn.ensemble import IsolationForest
    raw = da.load_raw(ctx.cfg)
    cols = ["WHTH", "WWSH", "SWSH", "WPPE", "WPTH", "WMSH", "WHTE"]
    X = raw[cols].dropna()
    if len(X) == 0:
        ctx.ax.text(0.5, 0.5, "no complete rows across the wave block", ha="center")
        return
    X = X.sample(min(20000, len(X)), random_state=42)
    scores = IsolationForest(n_estimators=100, random_state=42,
                             contamination=0.05, n_jobs=-1).fit_predict(X)
    ok = X[scores == 1]
    anom = X[scores == -1]
    ctx.ax.scatter(ok["WPPE"], ok["WHTH"], s=3, alpha=0.4, label="inlier", c="#2ca02c")
    ctx.ax.scatter(anom["WPPE"], anom["WHTH"], s=12, alpha=0.8, label="anomaly (5%)", c="#d62728")
    ctx.ax.set_xlabel("WPPE (s)"); ctx.ax.set_ylabel("WHTH (m)")
    ctx.ax.set_title("Isolation Forest: WHTH vs peak period"); ctx.ax.legend()


@figure("01_data", "timeseries_decomposition", "STL decomposition of flagship-mooring daily WHTH.")
def decomposition(ctx):
    from statsmodels.tsa.seasonal import STL
    raw = da.load_raw(ctx.cfg)
    lab = (raw.groupby([raw["LATITUDE"].round(3), raw["LONGITUDE"].round(3)])["WHTH"]
           .count().idxmax())
    mask = (raw["LATITUDE"].round(3) == lab[0]) & (raw["LONGITUDE"].round(3) == lab[1])
    daily = raw.loc[mask, "WHTH"].resample("1D").mean().interpolate(limit=3).dropna()
    stl = STL(daily, period=182).fit()   # semi-annual tidal cycle
    fig = plt.figure(figsize=(9, 7))
    for i, (name, series) in enumerate([("observed", stl.observed),
                                        ("trend", stl.trend),
                                        ("seasonal", stl.seasonal),
                                        ("residual", stl.resid)]):
        ax = fig.add_subplot(4, 1, i + 1)
        ax.plot(series.index, series.values, linewidth=0.5, color=MOORING_PALETTE[i])
        ax.set_ylabel(name)
    fig.suptitle(f"STL decomposition — daily WHTH, flagship mooring {lab}")
    fig.tight_layout()
    ctx.fig = fig
    ctx.ax = fig.axes[0]


@figure("01_data", "acf_pacf", "ACF/PACF of daily WHTH with 95% confidence bands.")
def acf_pacf(ctx):
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
    raw = da.load_raw(ctx.cfg)
    daily = raw["WHTH"].resample("1D").mean().interpolate(limit=3).dropna()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 6))
    plot_acf(daily, lags=60, ax=a1, alpha=0.05)
    plot_pacf(daily, lags=60, ax=a2, alpha=0.05, method="ywm")
    a1.set_title("Autocorrelation (daily WHTH)")
    a2.set_title("Partial autocorrelation")
    fig.tight_layout()
    ctx.fig = fig
    ctx.ax = a1


@figure("01_data", "lag_plots", "Lag scatter plots of WHTH (lags 1/6/12/24/48).")
def lag_plots(ctx):
    raw = da.load_raw(ctx.cfg)
    w = raw["WHTH"].dropna().sample(min(30000, raw["WHTH"].notna().sum()), random_state=42)
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.2))
    for ax, lag in zip(axes, [1, 6, 12, 24, 48]):
        ax.scatter(w.shift(lag), w, s=2, alpha=0.25, c="#1f77b4")
        ax.set_title(f"lag {lag} ({(lag*2)//24}d {(lag*2)%24}h)")
        ax.set_xlabel("WHTH(t-k)"); ax.set_ylabel("WHTH(t)")
    fig.tight_layout()
    ctx.fig = fig
    ctx.ax = axes[0]


@figure("01_data", "hexbin_whth_whte", "Hexbin density: WHTH vs WHTE (collinearity r=0.996).")
def hexbin_whth(ctx):
    raw = da.load_raw(ctx.cfg)
    s = raw[["WHTH", "WHTE"]].dropna().sample(min(50000, len(raw)), random_state=42)
    hb = ctx.ax.hexbin(s["WHTE"], s["WHTH"], gridsize=60, cmap="viridis", mincnt=1)
    plt.colorbar(hb, ax=ctx.ax, label="count")
    r = sp_stats.pearsonr(s["WHTE"], s["WHTH"])[0]
    ctx.ax.set_xlabel("WHTE (m)"); ctx.ax.set_ylabel("WHTH (m)")
    ctx.ax.set_title(f"WHTH vs WHTE hexbin (r = {r:.3f})")


@figure("01_data", "qq_plot_whth", "Q-Q plot of WHTH against the normal distribution.")
def qq_whth(ctx):
    raw = da.load_raw(ctx.cfg)
    s = raw["WHTH"].dropna()
    sp_stats.probplot(s, dist="norm", plot=ctx.ax)
    ctx.ax.set_title("Q-Q plot: WHTH vs Normal")


@figure("01_data", "drift_psi", "Population Stability Index of WHTH between consecutive deployments (per mooring).")
def drift_psi(ctx):
    raw = da.load_raw(ctx.cfg)
    rows = []
    for lab, g in raw.groupby([raw["LATITUDE"].round(2), raw["LONGITUDE"].round(2)]):
        g = g.dropna(subset=["WHTH"]).sort_index()
        if len(g) == 0:
            continue   # moorings with zero WHTH records (empty group breaks year min/max)
        for yr in range(int(g.index.year.min()), int(g.index.year.max()) + 1):
            a, b = g[g.index.year == yr]["WHTH"], g[g.index.year == yr + 1]["WHTH"]
            if len(a) < 100 or len(b) < 100:
                continue
            bins = np.quantile(pd.concat([a, b]), np.linspace(0, 1, 11))
            pa = np.histogram(a, bins=bins)[0] / len(a) + 1e-9
            pb = np.histogram(b, bins=bins)[0] / len(b) + 1e-9
            psi = float(np.sum((pa - pb) * np.log(pa / pb)))
            rows.append({"mooring": f"{lab[0]:.2f},{lab[1]:.2f}", "year": yr, "PSI": psi})
    d = pd.DataFrame(rows)
    if d.empty:
        ctx.ax.text(0.5, 0.5, "insufficient deployment pairs", ha="center")
        return
    sns.boxplot(data=d, x="mooring", y="PSI", ax=ctx.ax)
    ctx.ax.axhline(0.1, color="r", linestyle="--", label="PSI=0.1 (minor drift)")
    ctx.ax.axhline(0.25, color="k", linestyle="--", label="PSI=0.25 (major drift)")
    ctx.ax.tick_params(axis="x", rotation=30)
    ctx.ax.set_title("WHTH drift between consecutive years (per mooring)")
    ctx.ax.legend()


@figure("01_data", "cadence_histogram", "Sampling-interval histogram (raw data).")
def cadence_hist(ctx):
    raw = da.load_raw(ctx.cfg)
    d = raw.index.to_series().diff().dt.total_seconds().dropna() / 3600
    d = d[(d > 0) & (d < 24)]
    ctx.ax.hist(d, bins=200, color="#1f77b4")
    ctx.ax.set_xlabel("sampling interval (h)"); ctx.ax.set_ylabel("count")
    ctx.ax.set_title(f"Sampling cadence (mode {d.mode().iloc[0]:.2f} h; "
                     f"{len(d):,} consecutive pairs)")


@figure("01_data", "n_samples_per_bin", "Distribution of the n_samples_in_bin feature (2h bin occupancy).")
def nsamples_bin(ctx):
    _df, _s, feats_df, feat_cols, _w, _b = da.load_pipeline_view(ctx.cfg)
    if "n_samples_in_bin" not in feats_df.columns:
        ctx.ax.text(0.5, 0.5, "feature not present (v2.3 required)", ha="center")
        return
    sns.histplot(feats_df["n_samples_in_bin"].dropna(), bins=30, ax=ctx.ax)
    ctx.ax.set_xlabel("samples per 2h bin"); ctx.ax.set_ylabel("count")
    ctx.ax.set_title("2h-bin occupancy after resampling")


@figure("01_data", "wave_rose_all", "Wave rose of WHTH by direction (all moorings).")
def wave_rose(ctx):
    raw = da.load_raw(ctx.cfg)
    s = raw[["WHTH", "WPDI"]].dropna().sample(min(60000, len(raw)), random_state=42)
    theta = np.deg2rad(s["WPDI"])
    r = s["WHTH"]
    ax = plt.subplot(111, projection="polar")
    ax.scatter(theta, r, s=2, alpha=0.3, c="#1f77b4")
    ax.set_theta_zero_location("N"); ax.set_theta_direction(-1)
    ax.set_title("Wave rose: WHTH vs direction (WPDI)")
    ctx.fig = ax.figure
    ctx.ax = ax


@figure("01_data", "deployment_gantt", "Deployment cartography: data coverage 2007-2025 per mooring.")
def deployment_gantt(ctx):
    raw = da.load_raw(ctx.cfg)
    keys = raw.groupby([raw["LATITUDE"].round(3), raw["LONGITUDE"].round(3)])
    rows = []
    for i, (lab, g) in enumerate(keys):
        rows.append({"mooring": f"{lab[0]:.3f},{lab[1]:.3f}",
                     "start": g.index.min(), "end": g.index.max(), "i": i})
    d = pd.DataFrame(rows).sort_values("start")
    cmap = mooring_color_map(d["mooring"])
    for i, r in d.iterrows():
        ctx.ax.barh(r["i"], (r["end"] - r["start"]).days, left=r["start"].toordinal(),
                    height=0.6, color=cmap[r["mooring"]], alpha=0.85)
    ctx.ax.set_yticks(d["i"]); ctx.ax.set_yticklabels(d["mooring"], fontsize=7)
    yrs = pd.date_range("2007", "2026", freq="YS")
    ctx.ax.set_xticks([y.toordinal() for y in yrs])
    ctx.ax.set_xticklabels([y.year for y in yrs], rotation=45)
    ctx.ax.set_title("Data coverage per mooring (deployment Gantt, 2007–2025)")


@figure("01_data", "data_density_calendar", "Data density calendar: rows per (year, month) across moorings.")
def density_calendar(ctx):
    raw = da.load_raw(ctx.cfg)
    grp = raw.groupby([raw.index.year, raw.index.month]).size().unstack().T
    sns.heatmap(grp, cmap="viridis", ax=ctx.ax, cbar_kws={"label": "rows"})
    ctx.ax.set_xlabel("year"); ctx.ax.set_ylabel("month")
    ctx.ax.set_title("Data density: rows per (year, month)")
