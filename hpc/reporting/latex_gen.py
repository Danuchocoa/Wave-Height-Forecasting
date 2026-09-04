#!/usr/bin/env python3
"""
latex_gen.py — LaTeX source generation for the report.

Builds sections/*.tex (figure wrappers around the per-figure .tex files),
tables/*.tex (booktabs sources + PNG renders), main.tex, and the figure
catalog README. Never compiles anything (no LaTeX on Bunya) — see
reports/COMPILE_LOCALLY.md.
"""

import json
import re
from pathlib import Path

SECTION_TITLES = {
    "01_data": ("01_data_exploration", "Data Exploration and Quality"),
    "02_preprocessing": ("02_preprocessing", "Preprocessing and Feature Engineering"),
    "03_training": ("03_training", "Training Dynamics"),
    "04_evaluation": ("04_evaluation", "Model Evaluation"),
    "05_comparison": ("05_comparison", "Model Comparison and Benchmarking"),
    "06_explainability": ("06_explainability", "Explainability and Interpretability"),
    "07_hpc": ("07_hpc", "Compute Performance and Profiling"),
    "08_hyperparameters": ("08_hyperparameters", "Hyperparameter Analysis"),
    "09_summary": ("09_summary", "Summary and Discussion"),
}


def tex_escape(s):
    if s is None:
        return ""
    for a, b in [("$", r"\$"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#"),
                 ("_", r"\_"), ("{", r"\{"), ("}", r"\}")]:
        s = str(s).replace(a, b)
    return s


def _fig_latex(name, caption):
    return (
        "\\begin{figure}[htbp]\n"
        "  \\centering\n"
        f"  \\input{{figures/{name[0]}/{name[1]}.tex}}\n"
        f"  \\caption{{{tex_escape(caption)}}}\n"
        f"  \\label{{fig:{name[1]}}}\n"
        "\\end{figure}\n\n")


def build_sections(root, results, captions):
    """results: list of {key: 'cat/name', status, ...} from report_core."""
    sections_dir = Path(root) / "sections"
    sections_dir.mkdir(parents=True, exist_ok=True)
    by_cat = {}
    for r in results:
        cat, name = r["key"].split("/", 1)
        by_cat.setdefault(cat, []).append((name, r))

    written = []
    for cat, (fname, title) in SECTION_TITLES.items():
        figs = sorted(by_cat.get(cat, []))
        if not figs:
            continue
        tex = [f"% {title} — {len(figs)} figures",
               f"\\section{{{title}}}"]
        for name, r in figs:
            cap = captions.get(f"{cat}/{name}", name.replace("_", " "))
            tex.append(_fig_latex((cat, name), cap))
        path = sections_dir / f"{fname}.tex"
        path.write_text("\n".join(tex) + "\n", encoding="utf-8")
        written.append((fname, title, len(figs)))
    return written


def build_tables(root, cfg, results_json, discovery):
    tables_dir = Path(root) / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    out = []

    # leaderboard (booktabs)
    rows = [(k, v["rmse"], v["r2"])
            for k, v in results_json.items()
            if isinstance(v, dict) and "rmse" in v]
    if rows:
        body = "\n".join(
            f"    {tex_escape(k)} & {rmse:.4f} & {r2:.4f} \\\\" for k, rmse, r2 in rows)
        tex = ("\\begin{table}[htbp]\n  \\centering\n"
               "  \\caption{Test-set leaderboard (window basis).}\n"
               "  \\label{tab:leaderboard}\n"
               "  \\begin{tabular}{lrr}\n    \\toprule\n"
               "    Model & RMSE (m) & $R^2$ \\\\\n    \\midrule\n"
               f"{body}\n    \\bottomrule\n"
               "  \\end{tabular}\n\\end{table}\n")
        (tables_dir / "leaderboard.tex").write_text(tex, encoding="utf-8")
        out.append("leaderboard")

    # auto-discovery
    if discovery:
        body = "\n".join(f"    {tex_escape(str(k))} & {tex_escape(str(v))[:60]} \\\\"
                         for k, v in discovery.items())
        tex = ("\\begin{table}[htbp]\n  \\centering\n"
               "  \\caption{Auto-discovery verdicts (property detectors).}\n"
               "  \\label{tab:autodiscovery}\n"
               "  \\begin{tabular}{ll}\n    \\toprule\n"
               "    Property & Verdict \\\\\n    \\midrule\n"
               f"{body}\n    \\bottomrule\n"
               "  \\end{tabular}\n\\end{table}\n")
        (tables_dir / "auto_discovery.tex").write_text(tex, encoding="utf-8")
        out.append("auto_discovery")
    return out


def build_main(root, sections, table_names):
    inputs = "\n".join(f"\\input{{sections/{fname}}}" for fname, _, _ in sections)
    tables_in = "\n".join(f"\\input{{tables/{t}}}" for t in table_names)
    tex = r"""\documentclass[11pt]{article}
\usepackage[margin=2.5cm]{geometry}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usepackage[hidelinks]{hyperref}

\title{Physics-Informed Wave-Height Forecasting on the IMOS National Mooring
Network\\ \large Pipeline, Data and Model Audit — Automated Report}
\author{Automated reporting system (hpc/reporting)}
\date{\today}

\begin{document}
\maketitle
\tableofcontents
\listoffigures
\listoftables
\newpage

""" + tables_in + "\n\n" + inputs + r"""
\end{document}
"""
    (Path(root) / "main.tex").write_text(tex, encoding="utf-8")
    return Path(root) / "main.tex"


def build_readme(root, sections, results, captions):
    lines = ["# Figure Catalog — Automated Academic Report",
             "",
             "Generated by `hpc/reporting/generate_report.py` (PNG 300 DPI + `.tex` pairs).",
             "Vector plots are real PGFPlots code (`pgf_writer.py`); raster plots embed the PNG.",
             "",
             "## Compile locally",
             "See `COMPILE_LOCALLY.md` — `main.tex` is the master document.",
             "",
             "## Sections"]
    by_cat = {}
    for r in results:
        cat, name = r["key"].split("/", 1)
        by_cat.setdefault(cat, []).append((name, r))
    for cat, (fname, title) in SECTION_TITLES.items():
        figs = sorted(by_cat.get(cat, []))
        if not figs:
            continue
        lines.append(f"\n### {title} (`{cat}`) — {len(figs)} figures")
        for name, r in figs:
            cap = captions.get(f"{cat}/{name}", name.replace("_", " "))
            png = f"figures/{cat}/{name}.png"
            lines.append(f"- **`{name}`** — {cap}")
            lines.append(f"  ```latex\n  \\begin{{figure}}[htbp]\n    \\centering\n"
                         f"    \\includegraphics[width=\\textwidth]{{{png}}}\n"
                         f"    \\caption{{{cap}}}\n  \\end{{figure}}\n  ```")
    (Path(root) / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
