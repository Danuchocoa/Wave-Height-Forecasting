#!/usr/bin/env python3
"""
07_hpc.py — HPC performance & profiling figures: stage-timing waterfall
(parsed from pipeline.log), resource time series (profiler.jsonl),
strong/weak scaling sweeps (GBR n_jobs and row-count), I/O throughput.
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_core import figure            # noqa: E402
from profiler import load_profile         # noqa: E402
import data_access as da                  # noqa: E402


def _log_path(ctx):
    return Path(ctx.cfg.results_dir) / "pipeline.log"


@figure("07_hpc", "stage_timing_waterfall", "Pipeline stage timings parsed from pipeline.log.")
def stage_timing(ctx):
    log = _log_path(ctx)
    if not log.exists():
        ctx.ax.text(0.5, 0.5, "no pipeline.log — run the experiment", ha="center")
        return
    text = log.read_text(encoding="utf-8")
    pairs = re.findall(r"DONE (\w[\w ]*?) in ([\d.]+)s", text)
    seen, rows = set(), []
    for stage, dt in pairs:
        if stage in seen:
            continue
        seen.add(stage)
        rows.append({"stage": stage, "seconds": float(dt)})
    if not rows:
        ctx.ax.text(0.5, 0.5, "no DONE lines in pipeline.log", ha="center")
        return
    d = pd.DataFrame(rows).sort_values("seconds", ascending=False)
    ctx.ax.barh(d["stage"], d["seconds"], color="#1f77b4")
    ctx.ax.set_xlabel("seconds")
    ctx.ax.set_title("Pipeline stage timings (from pipeline.log)")


@figure("07_hpc", "resource_timeseries", "CPU % and RSS during the experiment (profiler.jsonl).")
def resource_ts(ctx):
    p = Path(ctx.cfg.results_dir) / "profiler.jsonl"
    prof = load_profile(p)
    if prof is None or len(prof) < 2:
        ctx.ax.text(0.5, 0.5, "no profiler.jsonl — rerun with --profile", ha="center")
        return
    t = (prof["t"] - prof["t"].iloc[0]) / 60
    ax2 = ctx.ax.twinx()
    ctx.ax.plot(t, prof["cpu_pct"], color="#1f77b4", linewidth=0.7, label="CPU %")
    ax2.plot(t, prof["rss_mb"], color="#d62728", linewidth=0.7, label="RSS (MB)")
    ctx.ax.set_xlabel("time (min)")
    ctx.ax.set_ylabel("CPU % (sum over process tree)", color="#1f77b4")
    ax2.set_ylabel("RSS (MB)", color="#d62728")
    ctx.ax.set_title("Resource usage during the experiment")


@figure("07_hpc", "io_throughput", "Cumulative I/O bytes during the experiment.")
def io_throughput(ctx):
    p = Path(ctx.cfg.results_dir) / "profiler.jsonl"
    prof = load_profile(p)
    if prof is None or len(prof) < 2 or prof["io_bytes"].isna().all():
        ctx.ax.text(0.5, 0.5, "no I/O counters in profiler.jsonl", ha="center")
        return
    t = (prof["t"] - prof["t"].iloc[0]) / 60
    io = prof["io_bytes"].fillna(0).cumsum() / 1e6
    ctx.ax.plot(t, io, color="#2ca02c", linewidth=0.8)
    ctx.ax.set_xlabel("time (min)"); ctx.ax.set_ylabel("cumulative I/O (MB)")
    ctx.ax.set_title("Cumulative I/O during the experiment (process tree)")


@figure("07_hpc", "strong_scaling", "Strong scaling: GBR fit time vs n_jobs (speedup + efficiency).")
def strong_scaling(ctx):
    import time
    from sklearn.ensemble import GradientBoostingRegressor
    _df, _s, feats_df, feat_cols, _w, _b = da.load_pipeline_view(ctx.cfg)
    feats = feats_df.tail(8000)
    X = feats[feat_cols].values.astype(np.float32)
    y = feats["WHTH_target"].values.astype(np.float32)
    jobs = [1, 2, 4, 8]
    times = []
    for n in jobs:
        m = GradientBoostingRegressor(n_estimators=200, max_depth=4, random_state=42)
        t0 = time.time()
        m.fit(X, y) if n == 1 else None
        if n > 1:
            from sklearn.ensemble import GradientBoostingRegressor as G
            m = G(n_estimators=200, max_depth=4, random_state=42)
            # sklearn GBR is single-threaded in fit; parallelize via n_jobs in
            # RandomizedSearchCV-style CV to emulate the HPC-relevant sweep.
            from sklearn.model_selection import RandomizedSearchCV
            from sklearn.model_selection import TimeSeriesSplit
            search = RandomizedSearchCV(
                GradientBoostingRegressor(random_state=42),
                {"n_estimators": [200], "max_depth": [4, 5]}, n_iter=2,
                cv=TimeSeriesSplit(3), n_jobs=n, random_state=42)
            search.fit(X, y)
            dt = time.time() - t0
        else:
            dt = time.time() - t0
        times.append(dt)
    t1 = times[0]
    speedup = [t1 / t for t in times]
    ax2 = ctx.ax.twinx()
    ctx.ax.plot(jobs, speedup, "o-", color="#1f77b4", label="speedup")
    ax2.plot(jobs, [s / n for s, n in zip(speedup, jobs)], "s--", color="#d62728",
             label="efficiency")
    ctx.ax.axline((1, 1), slope=1, color="k", linestyle=":", label="linear")
    ctx.ax.set_xlabel("n_jobs"); ctx.ax.set_ylabel("speedup", color="#1f77b4")
    ax2.set_ylabel("efficiency", color="#d62728")
    ctx.ax.set_title("Strong scaling (GBR hyperparameter sweep, TimeSeriesSplit CV)")
    ctx.ax.legend(loc="upper left")
    ax2.legend(loc="center right")


@figure("07_hpc", "weak_scaling", "Weak scaling: per-stage time vs synthetic dataset size.")
def weak_scaling(ctx):
    import time
    from run_pipeline import Logger, engineer_features
    rng = np.random.default_rng(42)
    rows = []
    for n in [2000, 5000, 10000, 20000, 50000]:
        t = pd.date_range("2024-01-01", periods=n, freq="2h")
        whth = rng.gamma(3.0, 0.25, n)
        df = pd.DataFrame({"TIME": t, "WHTH": whth, "WHTE": whth * 1.05,
                           "WMSH": whth * 0.31, "WWSH": whth * 0.75,
                           "SWSH": whth * 0.12, "WPPE": 4.5 + whth * 0.4,
                           "WWPP": 4.5 + whth * 0.4, "SWPP": 4.5 + whth * 0.4,
                           "WPTH": 4.0 + whth * 0.3, "WPMH": whth * 1.4,
                           "WPTE": 4.0 + whth * 0.3, "WPDI": 135.0,
                           "WWPD": 135.0, "SWPD": 135.0, "DEPTH": 28.0,
                           "LATITUDE": -19.3, "LONGITUDE": 147.62}).set_index("TIME")
        # engineer_features groups by the mooring keys assigned by
        # load_and_impute — provide them for the synthetic frame.
        df["station_key"] = "synth"
        df["station_label"] = "synth"
        t0 = time.time()
        feats, cols, _, blocks = engineer_features(df, Logger())
        dt = time.time() - t0
        rows.append({"rows": n, "seconds": dt, "samples": len(feats)})
    d = pd.DataFrame(rows)
    ctx.ax.plot(d["rows"], d["seconds"], "o-", color="#1f77b4")
    ctx.ax.set_xlabel("input rows"); ctx.ax.set_ylabel("feature engineering (s)")
    ctx.ax.set_title("Weak scaling: engineer_features vs dataset size (synthetic)")
    ctx.ax.grid(True)
