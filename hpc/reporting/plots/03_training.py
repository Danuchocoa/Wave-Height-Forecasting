#!/usr/bin/env python3
"""
03_training.py — training dynamics from fpt_history (results.json):
loss curves (raw/log/smoothed), LR schedule, early-stopping markers,
checkpoint progression.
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


def _hist_or_skip(ctx):
    h = da.load_history(ctx.cfg)
    if not h or "train" not in h:
        ctx.ax.text(0.5, 0.5, "no fpt_history in results.json — run the experiment first",
                    ha="center", va="center")
        return None
    return h


@figure("03_training", "loss_curves_raw", "FPT train/val MSE per epoch (raw).")
def loss_raw(ctx):
    h = _hist_or_skip(ctx)
    if h is None:
        return
    ctx.ax.plot(h["train"], label="train", color="#1f77b4")
    ctx.ax.plot(h["val"], label="val", color="#d62728")
    ctx.ax.set_xlabel("epoch"); ctx.ax.set_ylabel("MSE")
    ctx.ax.set_title("FPT training: raw MSE per epoch")
    ctx.ax.legend()


@figure("03_training", "loss_curves_log", "FPT train/val MSE (log scale).")
def loss_log(ctx):
    h = _hist_or_skip(ctx)
    if h is None:
        return
    ctx.ax.plot(h["train"], label="train", color="#1f77b4")
    ctx.ax.plot(h["val"], label="val", color="#d62728")
    ctx.ax.set_yscale("log")
    ctx.ax.set_xlabel("epoch"); ctx.ax.set_ylabel("MSE (log)")
    ctx.ax.set_title("FPT training: log-scale MSE")
    ctx.ax.legend()


@figure("03_training", "loss_curves_smoothed", "FPT loss curves, EMA-smoothed (span 5).")
def loss_smooth(ctx):
    h = _hist_or_skip(ctx)
    if h is None:
        return
    s = pd.Series(h["train"]).ewm(span=5).mean()
    v = pd.Series(h["val"]).ewm(span=5).mean()
    ctx.ax.plot(s, label="train (EMA5)", color="#1f77b4")
    ctx.ax.plot(v, label="val (EMA5)", color="#d62728")
    best = int(np.argmin(h["val"]))
    ctx.ax.axvline(best, color="k", linestyle="--",
                   label=f"best val @ epoch {best + 1}")
    ctx.ax.set_xlabel("epoch"); ctx.ax.set_ylabel("MSE")
    ctx.ax.set_title("FPT training: smoothed loss with best-epoch marker")
    ctx.ax.legend()


@figure("03_training", "lr_schedule", "Learning-rate schedule (ReduceLROnPlateau).")
def lr_schedule(ctx):
    h = _hist_or_skip(ctx)
    if h is None or "lr" not in h or not h["lr"]:
        ctx.ax.text(0.5, 0.5, "no lr history", ha="center")
        return
    ctx.ax.step(range(1, len(h["lr"]) + 1), h["lr"], where="post", color="#9467bd")
    ctx.ax.set_xlabel("epoch"); ctx.ax.set_ylabel("learning rate")
    ctx.ax.set_title("FPT LR schedule (ReduceLROnPlateau)")
    ctx.ax.set_yscale("log")


@figure("03_training", "checkpoint_progression", "Best validation MSE progression (checkpoint quality over epochs).")
def ckpt_progression(ctx):
    h = _hist_or_skip(ctx)
    if h is None:
        return
    best = np.minimum.accumulate(h["val"])
    ctx.ax.plot(range(1, len(best) + 1), np.sqrt(best), color="#2ca02c")
    ctx.ax.scatter(int(np.argmin(h["val"])) + 1, np.sqrt(min(h["val"])),
                   color="#d62728", zorder=5,
                   label=f"best RMSE {np.sqrt(min(h['val'])):.4f}")
    ctx.ax.set_xlabel("epoch"); ctx.ax.set_ylabel("best val RMSE (m)")
    ctx.ax.set_title("Checkpoint progression: best validation RMSE")
    ctx.ax.legend()
