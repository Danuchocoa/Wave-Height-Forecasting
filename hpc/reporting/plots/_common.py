#!/usr/bin/env python3
"""Shared helpers for the report plot modules."""

import numpy as np
import pandas as pd

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import data_access as da   # noqa: E402

MODEL_COLORS = {"Persistence": "#7f7f7f", "FastPatchTransformer": "#1f77b4",
                "GradientBoosting": "#2ca02c", "Llama-3.1-8B+LoRA": "#d62728"}
# Short config keys (data.model_prediction_files) -> color
SHORT_COLORS = {"gbr": MODEL_COLORS["GradientBoosting"],
                "fpt": MODEL_COLORS["FastPatchTransformer"],
                "llama": MODEL_COLORS["Llama-3.1-8B+LoRA"]}
MOORING_PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
                   "#9467bd", "#8c564b", "#e377c2"]


def model_name_short(m):
    return {"FastPatchTransformer": "FPT", "GradientBoosting": "GBR",
            "Llama-3.1-8B+LoRA": "Llama"}.get(m, m)


def feat_frame(cfg):
    _df, stats, feats_df, feat_cols, whth_ref, blocks = da.load_pipeline_view(cfg)
    return feats_df, feat_cols


def predictions(ctx, model):
    return da.load_predictions(ctx.cfg, model)


def downsample_df(df, n):
    if len(df) <= n:
        return df
    return df.sample(n, random_state=ctx_seed(df, n))


def ctx_seed(df, n=0):
    return 42


def mooring_color_map(stations):
    uniq = sorted(set(stations))
    return {u: MOORING_PALETTE[i % len(MOORING_PALETTE)] for i, u in enumerate(uniq)}


def phys_boundaries(T, depth):
    """Stokes steepness cap H = (1/7) g T^2 / 2pi and McCowan cap 0.78*depth."""
    G = 9.81
    stokes = (1.0 / 7.0) * G * np.asarray(T, dtype=float) ** 2 / (2 * np.pi)
    mccowan = 0.78 * depth
    return stokes, mccowan


def bootstrap_ci(values, n_boot=1000, seed=42, alpha=0.05):
    rng = np.random.default_rng(seed)
    v = np.asarray(values, dtype=float)
    means = np.array([rng.choice(v, len(v), replace=True).mean() for _ in range(n_boot)])
    return float(np.percentile(means, 100 * alpha / 2)), float(np.percentile(means, 100 * (1 - alpha / 2)))
