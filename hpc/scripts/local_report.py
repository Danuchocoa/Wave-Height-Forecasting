#!/usr/bin/env python3
"""local_report.py — deliverables for the local RTX 5090 round.

Reads the six run dirs (outputs/runs/{model}/{hp}) and writes to
~/imos_wave/deliverables/:
  comparison.md       per model x config tables, raw + corrected, with the
                      published baseline rows (persistence/FPT/GBR/Patch-Llama)
  convergence/*.png   train/val MSE per epoch + val RMSE, best-epoch marker
  report.md           frozen-vs-full interpretation per model
  table_latex.tex     booktabs tables + one paragraph per model (paper notation)

Usage: python scripts/local_report.py   (after the run matrix completes)
"""
import json, os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = Path(os.path.expandvars(os.environ.get("IMOS_OUT", "~/imos_wave")))
RUNS = BASE / "outputs" / "runs"
OUT = BASE / "deliverables"
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "convergence").mkdir(exist_ok=True)

MODELS = [
    ("qwen3_8b", "Patch-Qwen3-8B", "Qwen3-8B", 4096),
    ("gemma3_4b", "Patch-Gemma3-4B", "Gemma-3-4B", 2560),
    ("ministral3_8b", "Patch-Ministral3-8B", "Ministral-3-8B", 4096),
]
# published results (paper Tables VI/VII) — reused, not re-run
BASELINES = [
    ("Persistence", 0.2949, 0.2708, None),
    ("FastPatchTransformer", 0.2410, 0.5132, 85.0),
    ("GradientBoosting", 0.2304, 0.5551, 87.9),
    ("Patch-Llama-3.1-8B+LoRA", 0.2066, 0.6153, 91.0),
]


def load(key, cfg):
    d = RUNS / key / cfg
    rp = d / "results.json"
    if not rp.exists():
        return None
    res = json.load(open(rp))
    run = json.load(open(d / "run.json"))
    ep = [json.loads(l) for l in open(d / "epochs.jsonl") if l.strip()]
    return res, run, ep


def f(v, nd=4):
    return f"{v:.{nd}f}" if isinstance(v, (int, float)) else "---"


# ------------------------------------------------------------------ convergence
for key, disp, name, hidden in MODELS:
    for cfg in ("frozen", "full"):
        got = load(key, cfg)
        if not got:
            print(f"SKIP {key}/{cfg}: no results.json yet")
            continue
        res, run, ep = got
        xs = [e["epoch"] + 1 for e in ep]
        tr = [e["train_loss"] for e in ep]
        vr = [np.sqrt(max(e["val_loss"], 0.0)) for e in ep]
        fig, ax1 = plt.subplots(figsize=(6.4, 3.2))
        ax1.plot(xs, tr, "o-", ms=3, lw=1.2, label="training MSE")
        ax1.set_xlabel("epoch"); ax1.set_ylabel("MSE (m$^2$)")
        ax2 = ax1.twinx()
        ax2.plot(xs, vr, "s--", ms=3, lw=1.2, color="tab:red", label="validation RMSE")
        ax2.set_ylabel("RMSE (m)", color="tab:red")
        best = [x for x, e in zip(xs, ep) if e.get("is_best")]
        for x in best:
            ax1.axvline(x, color="tab:green", lw=0.8, ls=":")
        lines = ax1.get_lines() + ax2.get_lines()
        ax1.legend(lines, [l.get_label() for l in lines], loc="best", fontsize=8)
        ax1.set_title(f"{disp} — {cfg} (best val RMSE "
                      f"{run.get('best_val_rmse') and f(run['best_val_rmse'],3)} m)")
        fig.tight_layout()
        fig.savefig(OUT / "convergence" / f"{key}_{cfg}.png", dpi=150)
        plt.close(fig)

# ------------------------------------------------------------------ tables
md = ["# Local RTX 5090 round: Qwen3-8B / Gemma-3-4B / Ministral-3-8B\n",
      "Corrected = after the physics-correction layer; raw = model output "
      "before it. Baselines are the published paper numbers (not re-run).\n"]
latex = [r"% Results of the local RTX 5090 round (booktabs). Corrected = after",
         r"% the physics-correction layer; raw = before it.",
         r"\begin{table}[!tbp]",
         r"\centering\footnotesize",
         r"\caption{Headline comparison on the window test set (10,754 windows). "
         r"Published baselines \cite{...} plus the local models; corrected metrics.",
         r"\label{tab:local5090}",
         r"\begin{tabular}{@{}lccc@{}}",
         r"\toprule",
         r"\textbf{Model} & \textbf{RMSE (m)} & \textbf{$R^2$} & \textbf{acc$_{\pm0.25}$ (\%)}\\",
         r"\midrule"]
for n, rm, r2, acc in BASELINES:
    latex.append(f"{n} & {rm} & {r2} & {acc if acc is not None else '---'}\\\\")
    md.append(f"| {n} | {rm} | {r2} | {acc if acc is not None else '---'} |")

for key, disp, name, hidden in MODELS:
    md.append(f"\n## {disp} (hidden {hidden})\n")
    md.append("| Configuration | RMSE raw | R$^2$ raw | acc raw (%) | RMSE corr | "
              "R$^2$ corr | acc corr (%) | violations | epochs |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    for cfg in ("frozen", "full"):
        got = load(key, cfg)
        if not got:
            md.append(f"| {cfg} | --- | --- | --- | --- | --- | --- | --- | --- |")
            continue
        res, run, ep = got
        md.append(f"| {cfg} | {f(res.get('rmse_raw'))} | {f(res.get('r2_raw'))} | "
                  f"{f(res.get('acc_pm025_raw'),1)} | {f(res['rmse'])} | "
                  f"{f(res['r2'])} | {f(res['acc_pm025'],1)} | "
                  f"{res.get('n_physics_corrections')} | {run.get('epochs_done')} |")
        row = (f"{disp}, {cfg} (proj.+head)" if cfg == "frozen"
               else f"{disp} + LoRA")
        latex.append(f"{row} & {f(res['rmse'])} & {f(res['r2'])} & "
                     f"{f(res['acc_pm025'],1)}\\\\")
    # highlight the best per-model row if both exist
latex += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
latex.append(r"\begin{table}[!tbp]")
latex.append(r"\centering\footnotesize")
latex.append(r"\caption{Frozen configuration: raw vs physics-corrected "
             r"(10,754 test windows).}")
latex.append(r"\label{tab:local5090frozen}")
latex.append(r"\begin{tabular}{@{}lcccc@{}}")
latex.append(r"\toprule")
latex.append(r"\textbf{Model} & \textbf{RMSE raw} & \textbf{RMSE corr} & "
             r"\textbf{$R^2$ raw} & \textbf{$R^2$ corr}\\")
latex.append(r"\midrule")
for key, disp, name, hidden in MODELS:
    got = load(key, "frozen")
    if not got:
        continue
    res = got[0]
    latex.append(f"{disp}, frozen & {f(res.get('rmse_raw'))} & {f(res['rmse'])} & "
                 f"{f(res.get('r2_raw'))} & {f(res['r2'])}\\\\")
latex += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
(OUT / "table_latex.tex").write_text("\n".join(latex))
(OUT / "comparison.md").write_text("\n".join(md))

# ------------------------------------------------------------------ narrative
rep = ["# Frozen vs full pipeline — interpretation\n"]
for key, disp, name, hidden in MODELS:
    fr = load(key, "frozen")
    fu = load(key, "full")
    if not (fr and fu):
        rep.append(f"## {disp}\n(run missing — regenerate the report when the "
                   f"matrix completes)\n")
        continue
    res_f, run_f, _ = fr
    res_u, run_u, _ = fu
    gain = res_f["rmse"] - res_u["rmse"]
    rep.append(f"## {disp}\n"
               f"The frozen {name} backbone with only the patch projection and "
               f"head trained attains a corrected RMSE of {f(res_f['rmse'])} m "
               f"({f(res_f['rmse_raw'])} m raw; the physics layer removes "
               f"{res_f['n_physics_corrections']} violations). The full pipeline "
               f"adds LoRA adaptation and reaches {f(res_u['rmse'])} m, a gain of "
               f"{f(gain,4)} m ({100*gain/res_f['rmse']:.1f}%), at "
               f"{run_u.get('n_trainable','?')} trainable parameters. ")
    if res_f["rmse_raw"] > res_f["rmse"]:
        rep[-1] += ("Most of the frozen variant's error is model error rather "
                    "than feasibility error: the correction layer recovers "
                    f"{f(res_f['rmse_raw']-res_f['rmse'],4)} m.")
    rep.append("")
(OUT / "report.md").write_text("\n".join(rep))
print(f"deliverables written to {OUT}")
