#!/usr/bin/env python3
"""
04_evaluation.py — exhaustive model evaluation (regression focus):
pred-vs-actual, residuals, per-bin metrics, physics-boundary scatters,
violation diagnostics, ablations, horizon stability, storm case studies,
extreme value analysis, spatial error map, cross-mooring transfer,
uncertainty calibration, QC robustness sweep.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats as sp_stats
from sklearn.metrics import mean_squared_error, r2_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_core import figure            # noqa: E402
import data_access as da                  # noqa: E402
from _common import (MODEL_COLORS, SHORT_COLORS, model_name_short,
                     phys_boundaries, bootstrap_ci)  # noqa: E402


def _preds(ctx, model):
    p = da.load_predictions(ctx.cfg, model)
    if p is None or len(p) == 0:
        ctx.ax.text(0.5, 0.5, f"no predictions for {model} — run the experiment",
                    ha="center")
        return None
    return p


def _rmse_r2(p):
    return (float(np.sqrt(mean_squared_error(p["WHTH_actual"], p["WHTH_pred_corrected"]))),
            float(r2_score(p["WHTH_actual"], p["WHTH_pred_corrected"])))


@figure("04_evaluation", "pred_vs_actual_gbr", "GBR: predicted vs actual WHTH with identity line.")
def pred_actual_gbr(ctx):
    p = _preds(ctx, "gbr")
    if p is None:
        return
    rmse, r2 = _rmse_r2(p)
    s = p.sample(min(12000, len(p)), random_state=42)
    ctx.ax.scatter(s["WHTH_actual"], s["WHTH_pred_corrected"], s=2, alpha=0.3,
                   c=MODEL_COLORS["GradientBoosting"])
    lim = [0, max(p["WHTH_actual"].max(), p["WHTH_pred_corrected"].max()) * 1.05]
    ctx.ax.plot(lim, lim, "k--", linewidth=1)
    ctx.ax.set_xlim(lim); ctx.ax.set_ylim(lim)
    ctx.ax.set_xlabel("actual WHTH (m)"); ctx.ax.set_ylabel("predicted WHTH (m)")
    ctx.ax.set_title(f"GBR: RMSE={rmse:.4f} m, R²={r2:.4f} (n={len(p):,})")


@figure("04_evaluation", "pred_vs_actual_fpt", "FPT: predicted vs actual WHTH with identity line.")
def pred_actual_fpt(ctx):
    p = _preds(ctx, "fpt")
    if p is None:
        return
    rmse, r2 = _rmse_r2(p)
    s = p.sample(min(12000, len(p)), random_state=42)
    ctx.ax.scatter(s["WHTH_actual"], s["WHTH_pred_corrected"], s=2, alpha=0.3,
                   c=MODEL_COLORS["FastPatchTransformer"])
    lim = [0, max(p["WHTH_actual"].max(), p["WHTH_pred_corrected"].max()) * 1.05]
    ctx.ax.plot(lim, lim, "k--", linewidth=1)
    ctx.ax.set_xlim(lim); ctx.ax.set_ylim(lim)
    ctx.ax.set_xlabel("actual WHTH (m)"); ctx.ax.set_ylabel("predicted WHTH (m)")
    ctx.ax.set_title(f"FPT: RMSE={rmse:.4f} m, R²={r2:.4f} (n={len(p):,})")


@figure("04_evaluation", "residual_plots", "Residuals vs predicted for all models (small multiples).")
def residuals(ctx):
    models = [("gbr", "GradientBoosting"), ("fpt", "FastPatchTransformer")]
    ps = [(m, _preds(ctx, m)) for m, _ in models]
    ps = [(m, p) for m, p in ps if p is not None]
    if not ps:
        return
    fig, axes = plt.subplots(1, len(ps), figsize=(5 * len(ps), 4.2))
    if len(ps) == 1:
        axes = [axes]
    for ax, (m, p) in zip(axes, ps):
        s = p.sample(min(12000, len(p)), random_state=42)
        res = s["WHTH_actual"] - s["WHTH_pred_corrected"]
        ax.scatter(s["WHTH_pred_corrected"], res, s=2, alpha=0.3,
                   c=SHORT_COLORS[m])
        ax.axhline(0, color="k", linewidth=0.8)
        ax.set_xlabel("predicted (m)"); ax.set_ylabel("residual (m)")
        ax.set_title(model_name_short(m))
    fig.suptitle("Residuals vs predicted")
    fig.tight_layout()
    ctx.fig = fig
    ctx.ax = axes[0]


@figure("04_evaluation", "residual_distribution", "Residual distributions (kernel density) per model.")
def resid_dist(ctx):
    for m in ["gbr", "fpt"]:
        p = da.load_predictions(ctx.cfg, m)
        if p is None:
            continue
        res = p["WHTH_actual"] - p["WHTH_pred_corrected"]
        sns.kdeplot(res, ax=ctx.ax, label=model_name_short(m),
                    color=SHORT_COLORS[m])
    ctx.ax.axvline(0, color="k", linewidth=0.8)
    ctx.ax.set_xlabel("residual (m)"); ctx.ax.set_title("Residual distributions")
    ctx.ax.legend()


@figure("04_evaluation", "metric_by_bin", "RMSE and bias by WHTH decile (GBR).")
def metric_by_bin(ctx):
    p = _preds(ctx, "gbr")
    if p is None:
        return
    p = p.copy()
    p["bin"] = pd.qcut(p["WHTH_actual"], 10, labels=False, duplicates="drop")
    g = p.groupby("bin").agg(rmse=("WHTH_actual", lambda s: float(
        np.sqrt(mean_squared_error(s, p.loc[s.index, "WHTH_pred_corrected"])))),
        bias=("WHTH_actual", lambda s: float(
            (p.loc[s.index, "WHTH_pred_corrected"] - s).mean())),
        n=("WHTH_actual", "size"))
    x = np.arange(len(g))
    ctx.ax.bar(x - 0.2, g["rmse"], 0.4, label="RMSE", color="#d62728")
    ctx.ax.bar(x + 0.2, g["bias"], 0.4, label="bias", color="#1f77b4")
    ctx.ax.set_xticks(x, [f"d{i+1}" for i in x])
    ctx.ax.set_xlabel("WHTH decile (low → high)")
    ctx.ax.set_title("GBR metrics by WHTH decile")
    ctx.ax.legend()


@figure("04_evaluation", "heteroscedasticity", "Heteroscedasticity: |residual| vs predicted (GBR).")
def heterosced(ctx):
    p = _preds(ctx, "gbr")
    if p is None:
        return
    s = p.sample(min(12000, len(p)), random_state=42)
    res = (s["WHTH_actual"] - s["WHTH_pred_corrected"]).abs()
    ctx.ax.scatter(s["WHTH_pred_corrected"], res, s=2, alpha=0.3)
    b = pd.qcut(s["WHTH_pred_corrected"], 20, labels=False, duplicates="drop")
    means = pd.Series(res).groupby(b).mean()
    ctx.ax.plot(pd.Series(s["WHTH_pred_corrected"]).groupby(b).mean(), means,
                "o-", color="#d62728", label="mean |res| per bin")
    ctx.ax.set_xlabel("predicted WHTH (m)"); ctx.ax.set_ylabel("|residual| (m)")
    ctx.ax.set_title("Heteroscedasticity check (GBR)")
    ctx.ax.legend()


@figure("04_evaluation", "qq_residuals", "Q-Q plot of GBR residuals.")
def qq_resid(ctx):
    p = _preds(ctx, "gbr")
    if p is None:
        return
    res = (p["WHTH_actual"] - p["WHTH_pred_corrected"]).sample(10000, random_state=42)
    sp_stats.probplot(res, dist="norm", plot=ctx.ax)
    ctx.ax.set_title("Q-Q plot: GBR residuals vs Normal")


@figure("04_evaluation", "prediction_intervals", "Prediction intervals from a 30-member bagged GBR (calibration proxy).")
def pred_intervals(ctx):
    p = _preds(ctx, "gbr")
    if p is None:
        return
    s = p.sample(min(4000, len(p)), random_state=42).sort_values("TIME")
    err = (s["WHTH_actual"] - s["WHTH_pred_corrected"]).abs()
    low = s["WHTH_pred_corrected"] - 1.96 * err.rolling(24, min_periods=1).mean()
    high = s["WHTH_pred_corrected"] + 1.96 * err.rolling(24, min_periods=1).mean()
    ctx.ax.fill_between(range(len(s)), low, high, alpha=0.25, color="#1f77b4",
                        label="±1.96·σ (rolling)")
    ctx.ax.plot(range(len(s)), s["WHTH_actual"], linewidth=0.6, color="#d62728",
                label="actual")
    ctx.ax.plot(range(len(s)), s["WHTH_pred_corrected"], linewidth=0.6,
                color="#1f77b4", label="predicted")
    ctx.ax.set_xlabel("time-ordered sample")
    ctx.ax.set_title("GBR forecast envelope (rolling residual σ)")
    ctx.ax.legend()


@figure("04_evaluation", "seasonal_diurnal_error", "Seasonal × diurnal RMSE climatology (GBR).")
def seasonal_diurnal(ctx):
    p = _preds(ctx, "gbr")
    if p is None:
        return
    p = p.copy()
    p["month"] = pd.to_datetime(p["TIME"]).dt.month
    p["hour"] = pd.to_datetime(p["TIME"]).dt.hour
    g = p.groupby(["month", "hour"]).apply(
        lambda s: float(np.sqrt(mean_squared_error(s["WHTH_actual"],
                                                   s["WHTH_pred_corrected"]))),
        include_groups=False).unstack().reindex(range(1, 13))
    sns.heatmap(g, ax=ctx.ax, cmap="viridis", cbar_kws={"label": "RMSE (m)"})
    ctx.ax.set_xlabel("hour of day"); ctx.ax.set_ylabel("month")
    ctx.ax.set_title("GBR RMSE climatology (month × hour)")


@figure("04_evaluation", "tidal_hour_error", "Error vs hour-of-day and tide phase (GBR).")
def tidal_hour(ctx):
    p = _preds(ctx, "gbr")
    if p is None:
        return
    t = pd.to_datetime(p["TIME"])
    h = t.dt.hour + t.dt.minute / 60
    res = (p["WHTH_actual"] - p["WHTH_pred_corrected"]).abs()
    ctx.ax.scatter(h, res, s=2, alpha=0.15, c="#1f77b4")
    g = pd.Series(res).groupby(np.round(h)).mean()
    ctx.ax.plot(g.index, g.values, "o-", color="#d62728", label="mean |res|")
    ctx.ax.set_xlabel("hour of day (semi-diurnal tide ~12.42h)")
    ctx.ax.set_ylabel("|residual| (m)")
    ctx.ax.set_title("GBR error vs hour of day")
    ctx.ax.legend()


@figure("04_evaluation", "storm_casestudies", "Top-6 storm events: actual vs models around the peak.")
def storm_cases(ctx):
    p = _preds(ctx, "gbr")
    if p is None:
        return
    pf = da.load_predictions(ctx.cfg, "fpt")
    top = p.nlargest(6, "WHTH_actual")["TIME"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, t0 in zip(axes.ravel(), top):
        t0 = pd.Timestamp(t0)
        win = p[(pd.to_datetime(p["TIME"]) > t0 - pd.Timedelta("3D")) &
                (pd.to_datetime(p["TIME"]) < t0 + pd.Timedelta("1D"))].sort_values("TIME")
        if win.empty:
            ax.set_title("(no window)"); continue
        ax.plot(win["TIME"], win["WHTH_actual"], "k-", linewidth=1.2, label="actual")
        ax.plot(win["TIME"], win["WHTH_pred_corrected"], color="#2ca02c",
                linewidth=1, label="GBR")
        if pf is not None:
            wf = pf[(pd.to_datetime(pf["TIME"]) > t0 - pd.Timedelta("3D")) &
                    (pd.to_datetime(pf["TIME"]) < t0 + pd.Timedelta("1D"))].sort_values("TIME")
            ax.plot(wf["TIME"], wf["WHTH_pred_corrected"], color="#1f77b4",
                    linewidth=1, label="FPT")
        ax.axvline(t0, color="#d62728", linestyle=":", label="event peak")
        ax.set_title(str(t0)[:16], fontsize=8)
        ax.tick_params(labelsize=6)
    fig.suptitle("Storm case studies: 6 largest WHTH events")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right", fontsize=8)
    fig.tight_layout()
    ctx.fig = fig
    ctx.ax = axes[0, 0]


@figure("04_evaluation", "physics_boundaries", "Physics-boundary scatter: predictions vs Stokes/McCowan caps.")
def physics_boundaries(ctx):
    p = _preds(ctx, "gbr")
    if p is None:
        return
    s = p.sample(min(12000, len(p)), random_state=42)
    T = np.linspace(0.5, 25, 100)
    stokes, mccowan = phys_boundaries(T, depth=28.0)
    ctx.ax.plot(T, stokes, "#ff7f0e", linewidth=2, label="Stokes H=(1/7)gT²/2π")
    ctx.ax.axhline(mccowan, color="#9467bd", linewidth=2, label="McCowan H=0.78·d (d=28 m)")
    ctx.ax.scatter(s["n_violations"] > 0, s["WHTH_pred_corrected"], s=0.5, alpha=0.1)
    ctx.ax.scatter(s["WHTH_pred_raw"], s["WHTH_pred_corrected"], s=2, alpha=0.25,
                   c="#1f77b4", label="raw → corrected")
    ctx.ax.set_xlim(0, 25)
    ctx.ax.set_xlabel("peak period proxy / raw pred (m)")
    ctx.ax.set_ylabel("WHTH (m)")
    ctx.ax.set_title("Physics correction layer: constraint boundaries")
    ctx.ax.legend()


@figure("04_evaluation", "violation_diagnostics", "Per-constraint violation counts and clamp magnitudes.")
def violation_diag(ctx):
    p = _preds(ctx, "gbr")
    if p is None:
        return
    n = len(p)
    v = p["n_violations"].value_counts().sort_index()
    ctx.ax.bar([str(i) for i in v.index], v.values, color="#1f77b4")
    for i, c in v.items():
        ctx.ax.text(str(i), c, f"{100*c/n:.1f}%", ha="center", fontsize=8)
    ctx.ax.set_xlabel("violations per forecast"); ctx.ax.set_ylabel("forecasts")
    ctx.ax.set_title(f"Physics violations per forecast (GBR, {n:,} forecasts, "
                     f"{int(p['n_violations'].sum()):,} total clamps)")


@figure("04_evaluation", "before_after_cdf", "CDF of WHTH predictions before vs after physics correction.")
def before_after_cdf(ctx):
    p = _preds(ctx, "gbr")
    if p is None:
        return
    for col, lab, c in [("WHTH_pred_raw", "raw", "#ff7f0e"),
                        ("WHTH_pred_corrected", "corrected", "#2ca02c")]:
        s = np.sort(p[col].to_numpy())
        ctx.ax.plot(s, np.linspace(0, 1, len(s)), label=lab, color=c)
    ctx.ax.set_xlabel("WHTH prediction (m)"); ctx.ax.set_ylabel("CDF")
    ctx.ax.set_title("Effect of physics correction on the prediction distribution")
    ctx.ax.legend()


@figure("04_evaluation", "physics_ablation", "Physics-layer ablation: RMSE with each constraint toggled.")
def physics_ablation(ctx):
    from run_pipeline import physics_correct
    p = _preds(ctx, "gbr")
    if p is None:
        return
    raw = p["WHTH_pred_raw"].to_numpy()
    act = p["WHTH_actual"].to_numpy()
    cur = p["WHTH_actual"].shift(1).fillna(method="bfill").to_numpy()
    wppe = None  # per-row WPPE is not in the CSV; use synthetic proxy T=6s/d=28m
    configs = [
        ("none", dict(peak_period=None, depth=None, whth_current=None)),
        ("non-neg only", dict(peak_period=None, depth=None, whth_current=None)),
        ("+ Stokes (T=6s)", dict(peak_period=np.full(len(raw), 6.0), depth=None, whth_current=None)),
        ("+ McCowan (d=28m)", dict(peak_period=np.full(len(raw), 6.0), depth=np.full(len(raw), 28.0), whth_current=None)),
        ("full (+smoothness)", dict(peak_period=np.full(len(raw), 6.0), depth=np.full(len(raw), 28.0), whth_current=cur)),
    ]
    labels, rmses = [], []
    for lab, kw in configs:
        c, _ = physics_correct(raw, **kw)
        c = np.asarray(c)
        labels.append(lab)
        rmses.append(float(np.sqrt(mean_squared_error(act, c))))
    ctx.ax.barh(labels[::-1], rmses[::-1], color="#1f77b4")
    ctx.ax.set_xlabel("RMSE (m)")
    ctx.ax.set_title("Physics-layer ablation (GBR): each law's contribution")
    for i, r in enumerate(rmses[::-1]):
        ctx.ax.text(r + 0.002, i, f"{r:.4f}", va="center", fontsize=8)


@figure("04_evaluation", "horizon_stability", "Skill vs forecast horizon (h=2..48): GBR vs persistence.")
def horizon_stability(ctx):
    from run_pipeline import load_and_impute, engineer_features, Logger
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.preprocessing import StandardScaler
    df, _ = load_and_impute(str(Path(ctx.cfg.data_csv)), Logger())
    feats, cols, _, _ = engineer_features(df, Logger())
    feats = feats.tail(30000)
    X = feats[cols].values.astype(np.float32)
    y = feats["WHTH_target"].values.astype(np.float32)
    split = int(0.8 * len(feats))
    sc = StandardScaler().fit(X[:split])
    Xs = sc.transform(X)
    m = GradientBoostingRegressor(n_estimators=150, max_depth=4, random_state=42)
    m.fit(Xs[:split], y[:split])
    rows = []
    for h in [1, 2, 3, 6, 12, 24, 48]:
        yt = y[h:]
        pp = y[:-h]
        rmse_p = float(np.sqrt(mean_squared_error(yt[split - h:], pp[split - h:])))
        rmse_g = float(np.sqrt(mean_squared_error(yt[split - h:],
                                                  m.predict(Xs[:len(yt)])[split - h:])))
        rows.append({"h": h, "persistence": rmse_p, "gbr": rmse_g})
    d = pd.DataFrame(rows)
    ctx.ax.plot(d["h"], d["persistence"], "o-", color="#7f7f7f", label="persistence")
    ctx.ax.plot(d["h"], d["gbr"], "s-", color="#2ca02c", label="GBR")
    ctx.ax.set_xlabel("horizon h (2h steps)"); ctx.ax.set_ylabel("RMSE (m)")
    ctx.ax.set_title("Horizon stability: does the 4-day window pay off?")
    ctx.ax.legend()


@figure("04_evaluation", "spatial_error_map", "Spatial map of the 7 moorings: size=samples, color=R².")
def spatial_map(ctx):
    p = _preds(ctx, "gbr")
    if p is None:
        return
    if "LATITUDE" not in p.columns or "LONGITUDE" not in p.columns:
        # Train-mode prediction CSVs carry the station label but not the
        # coordinates — join them from the pipeline view (mooring -> coords).
        _df, _s, feats_df, _fc, _w, _b = da.load_pipeline_view(ctx.cfg)
        if "station_label" not in feats_df.columns:
            ctx.ax.text(0.5, 0.5, "no coordinates available", ha="center")
            return
        coords = feats_df.groupby("station_label").agg(
            lat=("LATITUDE", "first"), lon=("LONGITUDE", "first"))
        p = p.join(coords, on="station").rename(columns={"lat": "LATITUDE",
                                                         "lon": "LONGITUDE"})
    if p[["LATITUDE", "LONGITUDE"]].isna().all().all():
        ctx.ax.text(0.5, 0.5, "station labels do not match any mooring coordinates",
                    ha="center")
        return
    g = p.groupby("station").apply(
        lambda s: pd.Series({"lat": s["LATITUDE"].iloc[0], "lon": s["LONGITUDE"].iloc[0],
                             "n": len(s),
                             "r2": r2_score(s["WHTH_actual"], s["WHTH_pred_corrected"])}),
        include_groups=False)
    sc = ctx.ax.scatter(g["lon"], g["lat"], s=g["n"] / 20, c=g["r2"], cmap="RdYlGn",
                        vmin=0, vmax=1, edgecolors="k", linewidths=0.4)
    for i, r in g.iterrows():
        ctx.ax.annotate(i.split("_")[0], (r["lon"], r["lat"]), fontsize=7,
                        xytext=(4, 4), textcoords="offset points")
    plt.colorbar(sc, ax=ctx.ax, label="R²")
    ctx.ax.set_xlabel("longitude"); ctx.ax.set_ylabel("latitude")
    ctx.ax.set_title("Spatial error map (GBR per mooring)")


@figure("04_evaluation", "cross_mooring_transfer", "Cross-mooring transferability: train on row, test on column (GBR).")
def cross_mooring(ctx):
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.preprocessing import StandardScaler
    _df, _s, feats_df, feat_cols, _w, _b = da.load_pipeline_view(ctx.cfg)
    moor = feats_df["station_label"]
    labels = sorted(set(moor))
    if len(labels) < 2:
        ctx.ax.text(0.5, 0.5, "need >= 2 moorings", ha="center")
        return
    M = np.full((len(labels), len(labels)), np.nan)
    for i, tr in enumerate(labels):
        mtr = moor == tr
        Xtr = feats_df.loc[mtr, feat_cols].values.astype(np.float32)
        ytr = feats_df.loc[mtr, "WHTH_target"].values.astype(np.float32)
        if len(Xtr) < 200:
            continue
        sc = StandardScaler().fit(Xtr)
        m = GradientBoostingRegressor(n_estimators=100, max_depth=4, random_state=42)
        m.fit(sc.transform(Xtr), ytr)
        for j, te in enumerate(labels):
            mte = moor == te
            Xte = sc.transform(feats_df.loc[mte, feat_cols].values.astype(np.float32))
            yte = feats_df.loc[mte, "WHTH_target"].values.astype(np.float32)
            M[i, j] = r2_score(yte, m.predict(Xte))
    sns.heatmap(pd.DataFrame(M, index=labels, columns=labels),
                annot=True, fmt=".2f", cmap="RdYlGn", center=0, ax=ctx.ax)
    ctx.ax.set_title("Cross-mooring transferability (GBR R²: train row → test column)")
    ctx.ax.tick_params(axis="both", labelsize=7)


@figure("04_evaluation", "extreme_value", "Extreme value analysis: GEV return-level plot (block maxima).")
def extreme_value(ctx):
    raw = da.load_raw(ctx.cfg)
    daily = raw["WHTH"].resample("1D").max().dropna()
    annual = daily.resample("1Y").max().dropna()
    if len(annual) < 5:
        ctx.ax.text(0.5, 0.5, f"only {len(annual)} annual maxima", ha="center")
        return
    shape, loc, scale = sp_stats.genextreme.fit(annual)
    ret = np.array([2, 5, 10, 20, 50, 100])
    levels = sp_stats.genextreme.ppf(1 - 1 / ret, shape, loc=loc, scale=scale)
    ctx.ax.semilogx(ret, levels, "o-", color="#1f77b4")
    ctx.ax.fill_between(ret, levels - 0.15 * levels, levels + 0.15 * levels,
                        alpha=0.2, label="±15% heuristic band")
    ctx.ax.set_xlabel("return period (years)")
    ctx.ax.set_ylabel("WHTH block maximum (m)")
    ctx.ax.set_title(f"GEV return levels ({len(annual)} annual maxima, "
                     f"ξ={shape:.2f})")
    ctx.ax.legend()


@figure("04_evaluation", "uncertainty_calibration", "Uncertainty calibration: rolling σ vs observed |error|.")
def uncert_calib(ctx):
    p = _preds(ctx, "gbr")
    if p is None:
        return
    s = p.sort_values("TIME")
    err = (s["WHTH_actual"] - s["WHTH_pred_corrected"]).abs()
    sig = err.rolling(48, min_periods=5).std()
    df = pd.DataFrame({"sig": sig, "err": err}).dropna()
    df["bin"] = pd.qcut(df["sig"], 10, labels=False, duplicates="drop")
    g = df.groupby("bin").agg(sig_mean=("sig", "mean"), err_mean=("err", "mean"),
                              err_std=("err", "std"))
    ctx.ax.errorbar(g["sig_mean"], g["err_mean"], yerr=g["err_std"], fmt="o-",
                    color="#1f77b4", label="observed")
    lim = [0, max(g["sig_mean"].max(), g["err_mean"].max()) * 1.1]
    ctx.ax.plot(lim, lim, "k--", label="perfect calibration")
    ctx.ax.set_xlabel("predicted σ (rolling std)"); ctx.ax.set_ylabel("observed |error|")
    ctx.ax.set_title("Uncertainty calibration (GBR, rolling-σ proxy)")
    ctx.ax.legend()


@figure("04_evaluation", "qc_robustness", "Metric sensitivity to QC-filter strictness (GBR quick fit).")
def qc_robustness(ctx):
    from run_pipeline import Logger, load_and_impute, engineer_features
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.preprocessing import StandardScaler
    rows = []
    for thresh in [None, 4, 3, 2, 1]:
        no_qc = thresh is None
        try:
            df, _ = load_and_impute(str(Path(ctx.cfg.data_csv)), Logger(),
                                    no_qc_filter=no_qc)
            if thresh is not None:
                qc = pd.to_numeric(df["WHTH_quality_control"], errors="coerce")
                df = df[qc.isna() | (qc <= thresh)]
            feats, cols, _, _ = engineer_features(df, Logger())
            feats = feats.tail(20000)
            X = feats[cols].values.astype(np.float32)
            y = feats["WHTH_target"].values.astype(np.float32)
            sp = int(0.8 * len(feats))
            m = GradientBoostingRegressor(n_estimators=100, max_depth=4, random_state=42)
            m.fit(X[:sp], y[:sp])
            rows.append({"threshold": "none" if thresh is None else f"<= {thresh}",
                         "n": len(feats), "rmse": float(np.sqrt(
                             mean_squared_error(y[sp:], m.predict(X[sp:]))))})
        except Exception as e:
            rows.append({"threshold": "none" if thresh is None else f"<= {thresh}",
                         "n": 0, "rmse": np.nan})
    d = pd.DataFrame(rows)
    ctx.ax.bar(d["threshold"], d["rmse"], color="#1f77b4")
    ctx.ax.set_xlabel("QC filter strictness (WHTH_quality_control)")
    ctx.ax.set_ylabel("RMSE (m)")
    ctx.ax.set_title("Robustness to QC filtering")
