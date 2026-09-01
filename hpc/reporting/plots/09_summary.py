#!/usr/bin/env python3
"""
09_summary.py — summary figures: results table render, config table,
dataset summary table, per-mooring metric overview, executive metrics figure.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from report_core import figure            # noqa: E402
import data_access as da                  # noqa: E402
from _common import MODEL_COLORS          # noqa: E402


@figure("09_summary", "results_table", "Full leaderboard as a rendered table.")
def results_table(ctx):
    r = da.load_results(ctx.cfg)
    ctx.ax.axis("off")
    if not r:
        ctx.ax.text(0.5, 0.5, "no results.json", ha="center")
        return
    rows = [[k, f"{v['rmse']:.4f}", f"{v['r2']:.4f}"]
            for k, v in r.items() if isinstance(v, dict) and "rmse" in v]
    tbl = ctx.ax.table(cellText=rows, colLabels=["model", "RMSE (m)", "R²"],
                       loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.8)
    ctx.ax.set_title("Test-set leaderboard (window basis)")


@figure("09_summary", "dataset_summary_table", "Dataset summary as a rendered table.")
def dataset_table(ctx):
    raw = da.load_raw(ctx.cfg)
    ctx.ax.axis("off")
    rows = [
        ["rows", f"{len(raw):,}"],
        ["columns", str(raw.shape[1])],
        ["time range", f"{raw.index.min():%Y-%m-%d} → {raw.index.max():%Y-%m-%d}"],
        ["moorings (clustered)", "7 (4 with WHTH)"],
        ["WHTH missing", f"{100*raw['WHTH'].isna().mean():.1f}%"],
        ["dominant cadence", "2 h"],
        ["feature count (model)", "35"],
        ["window size", "48 steps = 4 days (time-contiguous)"],
        ["split", "80/10/10 + 48-row buffer"],
        ["physics constraints", "non-neg, Stokes, McCowan, |ΔH|≤1.5 m"],
    ]
    tbl = ctx.ax.table(cellText=rows, colLabels=["property", "value"],
                       loc="center", cellLoc="left")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.6)
    ctx.ax.set_title("Dataset & design summary")


@figure("09_summary", "per_mooring_overview", "Per-mooring RMSE and R² for every model.")
def per_mooring(ctx):
    r = da.load_results(ctx.cfg)
    ps = r.get("per_station", {})
    if not ps:
        ctx.ax.text(0.5, 0.5, "no per_station metrics", ha="center")
        return
    moor = sorted(ps)
    models = sorted({m for v in ps.values() for m in v})
    x = np.arange(len(moor))
    width = 0.8 / len(models)
    for i, m in enumerate(models):
        vals = [ps[mo].get(m, {}).get("rmse", np.nan) for mo in moor]
        ctx.ax.bar(x + i * width, vals, width, label=m)
    ctx.ax.set_xticks(x + 0.4, [m.split("_")[0] for m in moor], fontsize=8)
    ctx.ax.set_ylabel("RMSE (m)")
    ctx.ax.set_title("Per-mooring RMSE by model")
    ctx.ax.legend(fontsize=8)


@figure("09_summary", "executive_metrics", "Executive view: models vs metrics with physics-correction delta.")
def executive(ctx):
    r = da.load_results(ctx.cfg)
    p = da.load_predictions(ctx.cfg, "gbr")
    ctx.ax.axis("off")
    lines = [
        "EXECUTIVE SUMMARY — IMOS wave-height forecasting",
        "=" * 46,
        "7 physical moorings, 109k feature samples, 107k time-contiguous windows",
        "35 engineered features; QC-bad rows filtered; short gaps imputed",
        "",
    ]
    if r:
        for k in ["Persistence", "FastPatchTransformer", "GradientBoosting",
                  "Llama-3.1-8B+LoRA"]:
            if k in r and isinstance(r[k], dict):
                lines.append(f"  {k:28s} RMSE {r[k]['rmse']:.4f} m  R² {r[k]['r2']:.4f}")
    if p is not None and "n_violations" in p.columns:
        lines.append(f"  physics corrections: {int(p['n_violations'].sum()):,} clamps "
                     f"({100*p['n_violations'].sum()/max(1,len(p)):.1f}% of forecasts)")
    cfg_ = r.get("config", {})
    if cfg_:
        lines.append(f"  seed {cfg_.get('seed')} | split {cfg_.get('split')} | "
                     f"imputed {cfg_.get('n_imputed')} rows")
    ctx.ax.text(0.02, 0.95, "\n".join(lines), va="top", fontsize=9,
                family="monospace")
    ctx.ax.set_title("Executive summary")
