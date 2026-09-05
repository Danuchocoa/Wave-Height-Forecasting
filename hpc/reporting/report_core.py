#!/usr/bin/env python3
"""
report_core.py — framework for the reporting system.

  * yaml config loading (config/report_config.yaml)
  * consistent publication style (seaborn paper context, DejaVu fonts, palette)
  * @figure decorator: registers a plot function, handles PNG save (300 DPI),
    .tex export via pgf_writer, hash-based incremental caching, per-plot
    fail-safe (log + skip, never halt the batch)
  * parallel execution with ProcessPoolExecutor (respects config.jobs)

Plot functions are plain functions `(ctx, ...)` that draw on `ctx.ax` /
`ctx.fig`; the decorator takes care of everything else.
"""

import hashlib
import json
import os
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(HERE))          # for pgf_writer and plot modules
from pgf_writer import save_pgf        # noqa: E402

CATEGORY_DIRS = {
    "01_data": "01_data",
    "02_preprocessing": "02_preprocessing",
    "03_training": "03_training",
    "04_evaluation": "04_evaluation",
    "05_comparison": "05_comparison",
    "06_explainability": "06_explainability",
    "07_hpc": "07_hpc",
    "08_hyperparameters": "08_hyperparameters",
    "09_summary": "09_summary",
    "diagrams": "diagrams",
}

_REGISTRY = []           # list of (cat, name, fn, args, kwargs)
_CAPTIONS = {}           # figure_key -> suggested caption


class ReportConfig:
    """Thin wrapper over the yaml config with sensible defaults."""

    def __init__(self, path=None):
        import yaml
        self.raw = {}
        if path and os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                self.raw = yaml.safe_load(f) or {}
        self.dpi = int(_get(self.raw, ("output", "dpi"), 300))
        # env-var expansion so the HPC config can use $SCRATCH_IMOS/... paths
        self.root = Path(os.path.expandvars(_get(self.raw, ("output", "root"), "reports")))
        self.jobs = int(_get(self.raw, ("execution", "jobs"), min(8, max(1, os.cpu_count() - 2))))
        self.cache = bool(_get(self.raw, ("execution", "cache"), True))
        self.fail_fast = bool(_get(self.raw, ("execution", "fail_fast"), False))
        self.categories = dict(_get(self.raw, ("categories",), {}) or {})
        self.max_line = int(_get(self.raw, ("output", "max_points_per_line"), 4000))
        self.max_scatter = int(_get(self.raw, ("output", "max_scatter_points"), 15000))
        self.palette = _get(self.raw, ("style", "palette"), "tab10")
        self.context = _get(self.raw, ("style", "context"), "paper")
        self.seed = int(_get(self.raw, ("style", "seed"), 42))
        self.data_csv = Path(os.path.expandvars(
            _get(self.raw, ("data", "csv"), "datasets/cleaned_data_merged.csv")))
        self.results_dir = Path(os.path.expandvars(
            _get(self.raw, ("data", "results_dir"), "reports/_experiment")))
        self.checkpoint_dir = Path(os.path.expandvars(
            _get(self.raw, ("data", "checkpoint_dir"),
                 str(Path(_get(self.raw, ("data", "results_dir"), "reports/_experiment")) / "checkpoints"))))
        self.quick = False

    def category_on(self, cat):
        if cat == "diagrams":
            return self.categories.get("diagrams", True)
        return self.categories.get(cat, True)


def _get(d, keys, default):
    cur = d
    for k in keys:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(k, default)
    return cur


class PlotContext:
    """Holds per-plot state: figure, axes, category, name, config."""

    def __init__(self, fig, ax, cat, name, cfg):
        self.fig = fig
        self.ax = ax
        self.cat = cat
        self.name = name
        self.cfg = cfg

    @property
    def key(self):
        return f"{self.cat}/{self.name}"


def apply_style(cfg):
    sns.set_theme(context=cfg.context, style="whitegrid",
                  palette=cfg.palette, font=cfg.cfg_font if hasattr(cfg, "cfg_font") else "DejaVu Sans")
    plt.rcParams.update({
        "figure.dpi": 100, "savefig.dpi": cfg.dpi,
        "font.family": "DejaVu Sans",
        "axes.grid": True, "grid.alpha": 0.3,
        "figure.autolayout": True,
    })


def figure(cat, name, caption=None):
    """Decorator registering a plot function under (cat, name)."""
    def deco(fn):
        _REGISTRY.append((cat, name, fn))
        if caption:
            _CAPTIONS[f"{cat}/{name}"] = caption
        return fn
    return deco


def _dataset_fingerprint(cfg):
    """Short hash of the data files the plots depend on (cache key part)."""
    h = hashlib.sha256()
    paths = [cfg.data_csv, cfg.results_dir / "results.json"]
    for p in paths:
        p = Path(p)
        if p.exists():
            h.update(str(p).encode())
            h.update(str(p.stat().st_size).encode())
            h.update(str(p.stat().st_mtime).encode())
    return h.hexdigest()[:12]


def _render_one(job):
    """Worker: create figure, run the plot fn, save PNG + .tex. Returns status."""
    cat, name, fn, args, kwargs, cfg_dict, cache, fingerprint, root = job
    cfg = ReportConfig.__new__(ReportConfig)
    cfg.__dict__.update(cfg_dict)

    fig_dir = Path(root) / "figures" / CATEGORY_DIRS[cat]
    fig_dir.mkdir(parents=True, exist_ok=True)
    png_path = fig_dir / f"{name}.png"
    tex_path = fig_dir / f"{name}.tex"
    png_rel = png_path.relative_to(Path(root)).as_posix()

    h = hashlib.sha256(f"{cat}/{name}:{fingerprint}:{fn.__module__}".encode()).hexdigest()[:12]
    if cache and png_path.exists() and tex_path.exists():
        return {"key": f"{cat}/{name}", "status": "cached", "hash": h, "path": str(png_path)}

    try:
        fig, ax = plt.subplots(figsize=(6.4, 4.8))
        ctx = PlotContext(fig, ax, cat, name, cfg)
        fn(ctx, *args, **kwargs)
        fig.savefig(png_path, dpi=cfg.dpi, bbox_inches="tight")
        save_pgf(fig, tex_path, png_rel)
        plt.close(fig)
        return {"key": f"{cat}/{name}", "status": "ok", "hash": h, "path": str(png_path)}
    except Exception as e:
        plt.close("all")
        return {"key": f"{cat}/{name}", "status": "failed",
                "error": f"{type(e).__name__}: {e}",
                "trace": traceback.format_exc(limit=5)}


def run_all(cfg, selected_categories=None, force=False):
    """Execute every registered figure (parallel, fail-safe, cached)."""
    apply_style(cfg)
    fingerprint = _dataset_fingerprint(cfg)

    jobs = []
    for cat, name, fn in _REGISTRY:
        if selected_categories and cat not in selected_categories:
            continue
        if not cfg.category_on(cat):
            continue
        jobs.append((cat, name, fn, (), {},
                     cfg.__dict__, cfg.cache and not force, fingerprint, cfg.root))

    results, failed = [], []
    if not jobs:
        return results, failed

    # Spawn context: on Linux the default fork start method makes the workers
    # fail with "Cannot re-initialize CUDA in forked subprocess" when this
    # process has already touched CUDA (e.g. via bitsandbytes imported through
    # run_pipeline). If the spawn context is unavailable, run SERIALLY in this
    # process — never fall back to fork.
    try:
        import multiprocessing as mp
        pool = mp.get_context("spawn").ProcessPoolExecutor(max_workers=cfg.jobs)
        with pool:
            futs = [pool.submit(_render_one, j) for j in jobs]
            for fut in as_completed(futs):
                try:
                    r = fut.result()
                except Exception as e:
                    r = {"key": "?", "status": "failed", "error": str(e), "trace": ""}
                results.append(r)
                if r["status"] == "failed":
                    failed.append(r)
                    if cfg.fail_fast:
                        for f in futs:
                            f.cancel()
                        break
    except Exception:
        print("REPORT: parallel pool unavailable — running figures serially (no fork)")
        for j in jobs:
            r = _render_one(j)
            results.append(r)
            if r["status"] == "failed":
                failed.append(r)
                if cfg.fail_fast:
                    break

    results.sort(key=lambda r: r["key"])
    log_path = Path(cfg.root) / "failed_plots.log"
    if failed:
        with open(log_path, "w", encoding="utf-8") as f:
            for r in failed:
                f.write(f"[FAILED] {r['key']}: {r.get('error')}\n{r.get('trace', '')}\n\n")
    elif log_path.exists():
        log_path.unlink()

    ok = sum(1 for r in results if r["status"] in ("ok", "cached"))
    print(f"REPORT: {ok} figures ok/cached, {len(failed)} failed, "
          f"{sum(1 for r in results if r['status']=='cached')} cached")
    return results, failed


def captions():
    return dict(_CAPTIONS)


def registry():
    return list(_REGISTRY)
