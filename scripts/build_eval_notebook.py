#!/usr/bin/env python3
"""
build_eval_notebook.py — assemble IMOS_eval_colab.ipynb.

Evaluation-only notebook: reads the trained artifacts on Google Drive
(MyDrive/IMOS/outputs + checkpoints) and computes R2 / RMSE / MAE / bias /
correlation / tolerance-accuracy for every trained model, skill vs the
Persistence baseline, per-mooring breakdown, and paper-ready tables.
Runs alongside the main training notebook (CPU runtime is enough) and shows
the current-best Llama checkpoint live while training is in progress.

Usage:
  python scripts/build_eval_notebook.py

Requires: pip install nbformat   (dev-only; never runs inside Colab)
"""

import sys
from pathlib import Path

try:
    import nbformat as nbf
except ImportError:
    sys.exit("ERROR: nbformat is required to build the notebook.\n"
             "  pip install nbformat")

REPO = Path(__file__).resolve().parent.parent

# r-strings: the generated cell code keeps its literal \n escapes.
CELL_TITLE = r"""# IMOS Wave Forecasting — Model Evaluation (R² & Accuracy)

Reads the **trained** artifacts from Google Drive (`MyDrive/IMOS/outputs/` +
`checkpoints/`) — **no training, no GPU needed** (a CPU runtime works; A100
is fine too). Safe to run **while the main pipeline notebook is still
training**: FPT/GBR metrics evaluate immediately, the current-best Llama
checkpoint is shown live, and the Llama test metrics appear automatically
once its predictions CSV is written.

**Inputs** (produced by the main `IMOS_pipeline_colab.ipynb`):
- `outputs/results.json` — official test-set metrics + per-mooring metrics
- `outputs/predictions_{FastPatchTransformer,GradientBoosting,Llama-3.1-8B+LoRA}.csv`
- `checkpoints/pllama_best.pt` — live best-Llama status

**Outputs:** RMSE / R² / MAE / bias / correlation + forecast **accuracy**
(% of predictions within ±0.10 / ±0.25 / ±0.50 m of the observation) for
every trained model, skill vs Persistence, per-mooring breakdown, plots,
and paper-ready summary tables.

Run with **Run all** — nothing here modifies your trained models."""

CELL_MOUNT = r"""# ----------------------------------------------------------------------------
# [1] DRIVE MOUNT + ARTIFACT INVENTORY
# ----------------------------------------------------------------------------
import os, glob, time
from google.colab import drive

if not os.path.isdir("/content/drive/MyDrive"):
    print("Mounting Google Drive (approve the OAuth prompt)...")
    drive.mount("/content/drive", force_remount=True, timeout_ms=600000)

OUT = "/content/drive/MyDrive/IMOS/outputs"
CK  = "/content/drive/MyDrive/IMOS/checkpoints"
if not os.path.isdir(OUT):
    raise FileNotFoundError(
        "%s not found. Run the main pipeline notebook first (or point OUT at "
        "your outputs folder)." % OUT)

print("Outputs:")
for p in sorted(glob.glob(OUT + "/*")):
    print("  %-45s %8.1f MB  %s" % (os.path.basename(p), os.path.getsize(p) / 1e6,
                                     time.ctime(os.path.getmtime(p))))
if os.path.isdir(CK):
    print("Checkpoints:")
    for p in sorted(glob.glob(CK + "/*")):
        print("  %-45s %8.1f MB  %s" % (os.path.basename(p), os.path.getsize(p) / 1e6,
                                         time.ctime(os.path.getmtime(p))))"""

CELL_RESULTS = r"""# ----------------------------------------------------------------------------
# [2] OFFICIAL TEST-SET METRICS (results.json)
# ----------------------------------------------------------------------------
import json
import pandas as pd

res = json.load(open(OUT + "/results.json", encoding="utf-8"))

rows = []
for name, m in res.items():
    if isinstance(m, dict) and "rmse" in m:
        rows.append({"model": name, "RMSE (m)": round(m["rmse"], 4),
                     "R2": round(m["r2"], 4)})
tbl = pd.DataFrame(rows).sort_values("RMSE (m)")
print(tbl.to_string(index=False))

cfg = res.get("config", {})
print("")
print("Test setup: %s test rows | %s test windows | %s features | %s moorings | epochs cap %s"
      % (cfg.get("n_test"), cfg.get("windows_test"), cfg.get("n_features"),
         cfg.get("stations"), cfg.get("epochs")))"""

CELL_LLAMA_LIVE = r"""# ----------------------------------------------------------------------------
# [3] CURRENT BEST LLAMA — live status (works while the main notebook trains)
# ----------------------------------------------------------------------------
import time, torch

ckpt = CK + "/pllama_best.pt"
if os.path.isfile(ckpt):
    st = os.stat(ckpt)
    print("pllama_best.pt : %.1f MB | last saved %s" % (st.st_size / 1e6,
                                                         time.ctime(st.st_mtime)))
    try:
        ck = torch.load(ckpt, map_location="cpu", weights_only=True)
        if isinstance(ck, dict):
            print("best epoch     : %s" % ck.get("epoch"))
            print("best val loss  : %.6f" % float(ck.get("best_val", float("nan"))))
            print("n_feat         : %s" % ck.get("n_feat"))
        else:
            print("checkpoint has no metadata dict")
    except Exception as e:
        print("could not read checkpoint metadata:", str(e)[:200])
else:
    print("pllama_best.pt not written yet — Llama has not improved a validation epoch.")

log = OUT + "/pipeline.log"
if os.path.isfile(log):
    lines = open(log, encoding="utf-8").read().splitlines()
    llama_lines = [l for l in lines if "epoch" in l.lower() or "llama" in l.lower()][-8:]
    print("")
    print("--- last Llama log lines ---")
    print("\n".join(llama_lines if llama_lines else lines[-8:]))

print("")
print("NOTE: Llama test-set R2/accuracy appear in cells [4]-[8] automatically")
print("once training finishes and predictions_Llama-3.1-8B+LoRA.csv is written.")
print("Until then this cell shows the best validation checkpoint reached so far.")"""

CELL_PREDS = r"""# ----------------------------------------------------------------------------
# [4] METRICS RECOMPUTED FROM THE PREDICTION CSVs (+ forecast accuracy)
# ----------------------------------------------------------------------------
import numpy as np
import pandas as pd

MODELS = {
    "FastPatchTransformer": "predictions_FastPatchTransformer.csv",
    "GradientBoosting":     "predictions_GradientBoosting.csv",
    "Llama-3.1-8B+LoRA":    "predictions_Llama-3.1-8B+LoRA.csv",
}

eval_rows = []
for name, fname in MODELS.items():
    p = OUT + "/" + fname
    if not os.path.isfile(p):
        if name.startswith("Llama"):
            print("[SKIP] %s — still training; re-run this cell when its CSV lands" % name)
        else:
            print("[SKIP] %s — not trained (%s missing)" % (name, fname))
        continue
    d = pd.read_csv(p, low_memory=False)
    a = d["WHTH_actual"].to_numpy()
    c = d["WHTH_pred_corrected"].to_numpy()
    err = a - c
    rmse = float(np.sqrt(np.mean(err ** 2)))
    r2 = float(1 - np.sum(err ** 2) / np.sum((a - a.mean()) ** 2))
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))
    corr = float(np.corrcoef(a, c)[0, 1])
    acc = {tol: float(np.mean(np.abs(err) <= tol)) for tol in (0.10, 0.25, 0.50)}
    viol = int(d["n_violations"].sum()) if "n_violations" in d.columns else 0
    eval_rows.append({"model": name, "n": len(d), "RMSE (m)": round(rmse, 4),
                      "R2": round(r2, 4), "MAE (m)": round(mae, 4),
                      "bias (m)": round(bias, 4), "corr": round(corr, 4),
                      "acc ±0.10m": round(acc[0.10], 3),
                      "acc ±0.25m": round(acc[0.25], 3),
                      "acc ±0.50m": round(acc[0.50], 3), "clamps": viol})

eval_tbl = pd.DataFrame(eval_rows).sort_values("RMSE (m)")
print(eval_tbl.to_string(index=False))
print("")
print("'acc ±tol' = fraction of forecasts within tol metres of the observation")
print("'clamps'   = total physics-correction activations")"""

CELL_SKILL = r"""# ----------------------------------------------------------------------------
# [5] SKILL VS THE PERSISTENCE BASELINE
# ----------------------------------------------------------------------------
pers = res.get("Persistence", {})
pers_rmse = pers.get("rmse", float("nan"))
pers_r2 = pers.get("r2", float("nan"))
print("Persistence baseline (test set): RMSE=%.4f m, R2=%.4f" % (pers_rmse, pers_r2))
print("")
for _, r in eval_tbl.iterrows():
    skill = 1 - r["RMSE (m)"] / pers_rmse
    print("  %-26s RMSE skill = %+.1f%%   R2 %+.3f vs persistence %.3f"
          % (r["model"], 100 * skill, r["R2"], pers_r2))"""

CELL_PER_STATION = r"""# ----------------------------------------------------------------------------
# [6] PER-MOORING BREAKDOWN (results.json -> per_station)
# ----------------------------------------------------------------------------
ps = res.get("per_station", {})
if not ps:
    print("No per_station block in results.json.")
else:
    mrows = []
    for lab, models in sorted(ps.items()):
        for mname, mm in models.items():
            mrows.append({"mooring": lab, "model": mname, "n": mm.get("n"),
                          "RMSE (m)": round(mm["rmse"], 4), "R2": round(mm["r2"], 4)})
    md = pd.DataFrame(mrows)
    for mname in sorted(md["model"].unique()):
        sub = md[md["model"] == mname].sort_values("mooring")
        print("")
        print("== %s ==" % mname)
        print(sub.drop(columns="model").to_string(index=False))"""

CELL_PLOTS = r"""# ----------------------------------------------------------------------------
# [7] PLOTS — pred vs actual + RMSE comparison
# ----------------------------------------------------------------------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

avail = [(name, OUT + "/" + fname) for name, fname in MODELS.items()
         if os.path.isfile(OUT + "/" + fname)]
if not avail:
    print("No prediction CSVs to plot.")
else:
    n = len(avail)
    fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 4.2))
    if n == 1:
        axes = [axes]
    for ax, (name, p) in zip(axes, avail):
        d = pd.read_csv(p, low_memory=False)
        d = d.sample(min(6000, len(d)), random_state=42)
        ax.scatter(d["WHTH_actual"], d["WHTH_pred_corrected"], s=2, alpha=0.25)
        lim = [0, max(d["WHTH_actual"].max(), d["WHTH_pred_corrected"].max()) * 1.05]
        ax.plot(lim, lim, "k--", linewidth=1)
        ax.set_xlim(lim); ax.set_ylim(lim)
        ax.set_xlabel("actual WHTH (m)"); ax.set_ylabel("predicted (m)")
        ax.set_title(name)
    fig.suptitle("Predicted vs actual (test set)")
    plt.show()

    rmses = [r["RMSE (m)"] for r in eval_rows]
    names = [r["model"] for r in eval_rows]
    fig2, ax2 = plt.subplots(figsize=(8, 4))
    ax2.bar(names, rmses, color="#1f77b4", alpha=0.85)
    ax2.axhline(pers_rmse, color="#d62728", linestyle="--", label="persistence")
    ax2.set_ylabel("RMSE (m)")
    ax2.set_title("Test-set RMSE by model")
    ax2.tick_params(axis="x", rotation=15)
    ax2.legend()
    plt.show()"""

CELL_SUMMARY = r"""# ----------------------------------------------------------------------------
# [8] PAPER-READY SUMMARY (copy-paste)
# ----------------------------------------------------------------------------
print("=" * 64)
print("FINAL EVALUATION")
print("=" * 64)
for _, r in eval_tbl.sort_values("RMSE (m)").iterrows():
    print("  %-26s RMSE=%.4f m  R2=%.4f  MAE=%.4f m  acc±0.25m=%.1f%%"
          % (r["model"], r["RMSE (m)"], r["R2"], r["MAE (m)"], 100 * r["acc ±0.25m"]))
if len(eval_tbl):
    best = eval_tbl.sort_values("RMSE (m)").iloc[0]
    print("")
    print("Best model: %s (RMSE %.4f m, R2 %.4f)" % (best["model"], best["RMSE (m)"], best["R2"]))
print("=" * 64)"""


def build():
    cells = [
        nbf.v4.new_markdown_cell(CELL_TITLE),
        nbf.v4.new_code_cell(CELL_MOUNT),
        nbf.v4.new_code_cell(CELL_RESULTS),
        nbf.v4.new_code_cell(CELL_LLAMA_LIVE),
        nbf.v4.new_code_cell(CELL_PREDS),
        nbf.v4.new_code_cell(CELL_SKILL),
        nbf.v4.new_code_cell(CELL_PER_STATION),
        nbf.v4.new_code_cell(CELL_PLOTS),
        nbf.v4.new_code_cell(CELL_SUMMARY),
    ]
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "colab": {"provenance": []},
    }
    nbf.validate(nb)
    out = REPO / "notebooks" / "IMOS_eval_colab.ipynb"
    nbf.write(nb, str(out))
    print("Wrote %s (%d cells)" % (out, len(cells)))

    # static check: every code cell must compile
    nb2 = nbf.read(str(out), as_version=4)
    nbf.validate(nb2)
    for i, c in enumerate(nb2.cells):
        if c.cell_type == "code":
            compile(c.source, "eval-cell%d" % i, "exec")
    print("ALL CELLS COMPILE OK")


if __name__ == "__main__":
    build()
