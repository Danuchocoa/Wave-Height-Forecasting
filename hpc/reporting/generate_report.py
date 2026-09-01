#!/usr/bin/env python3
"""
generate_report.py — CLI entry point of the reporting system.

Usage:
  python -m hpc.reporting.generate_report --config config/report_config.yaml
  python -m hpc.reporting.generate_report --quick            # synthetic smoke
  python -m hpc.reporting.generate_report --profile          # resource profiler
  python -m hpc.reporting.generate_report --force            # bypass cache

Stages:
  1. (optional) run the pipeline experiment (train GBR+FPT + predictions)
  2. auto-discovery detectors
  3. parallel figure generation (PNG 300 DPI + .tex pairs, cached, fail-safe)
  4. LaTeX assembly (sections, tables, main.tex) + figure catalog README
"""

import argparse
import importlib
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

from report_core import ReportConfig, run_all, captions, registry  # noqa: E402
import data_access as da                                           # noqa: E402
import latex_gen                                                   # noqa: E402
from profiler import ProfileRunner                                 # noqa: E402

PLOT_MODULES = ["plots.01_data", "plots.02_preprocessing", "plots.03_training",
                "plots.04_evaluation", "plots.05_comparison",
                "plots.06_explainability", "plots.07_hpc",
                "plots.08_hyperparameters", "plots.09_summary", "diagrams"]


def main():
    ap = argparse.ArgumentParser(description="Generate the academic report.")
    ap.add_argument("--config", default="config/report_config.yaml")
    ap.add_argument("--quick", action="store_true",
                    help="synthetic 3-mooring smoke run (CI/dev)")
    ap.add_argument("--no-experiment", action="store_true",
                    help="skip the training experiment (use existing results)")
    ap.add_argument("--force-experiment", action="store_true",
                    help="retrain even if results exist")
    ap.add_argument("--profile", action="store_true",
                    help="sample CPU/RSS/I-O during the experiment")
    ap.add_argument("--jobs", type=int, default=None)
    ap.add_argument("--force", action="store_true", help="regenerate all figures")
    ap.add_argument("--categories", default=None,
                    help="comma-separated subset (e.g. 01_data,04_evaluation)")
    args = ap.parse_args()

    cfg = ReportConfig(args.config)
    cfg.quick = args.quick
    if args.jobs:
        cfg.jobs = args.jobs

    t0 = time.time()
    print("=" * 66)
    print("RESEARCH REPORT GENERATOR — hpc/reporting")
    print("=" * 66)

    # ── 1. experiment ─────────────────────────────────────────────
    if args.quick:
        cfg.data_csv = Path(temp_synthetic_for_quick())
        cfg.results_dir = Path("reports/_experiment_quick")
    if not args.no_experiment:
        need = (Path(cfg.results_dir) / "results.json").exists() and not args.quick \
            and not args.force_experiment
        if not need:
            if args.profile:
                ProfileRunner(Path(cfg.results_dir) / "profiler.jsonl").run(
                    _experiment_cmd(cfg, quick=args.quick))
            else:
                da.run_experiment(cfg, quick=args.quick)

    # ── 2. auto-discovery ─────────────────────────────────────────
    discovery = {}
    try:
        discovery = da.auto_discovery(cfg)
    except Exception as e:
        print(f"REPORT: auto-discovery skipped ({type(e).__name__}: {str(e)[:120]})")

    # ── 3. figures ────────────────────────────────────────────────
    for mod in PLOT_MODULES:
        importlib.import_module(mod)
    print(f"REPORT: registered {len(registry())} figure functions")

    selected = None
    if args.categories:
        selected = set(args.categories.split(","))
    results, failed = run_all(cfg, selected_categories=selected, force=args.force)
    if failed:
        print(f"REPORT: {len(failed)} figures FAILED (see reports/failed_plots.log)")

    # ── 4. LaTeX assembly ─────────────────────────────────────────
    results_json = da.load_results(cfg)
    sections = latex_gen.build_sections(cfg.root, results, captions())
    tables = latex_gen.build_tables(cfg.root, cfg, results_json, discovery)
    main_tex = latex_gen.build_main(cfg.root, sections, tables)
    latex_gen.build_readme(cfg.root, sections, results, captions())

    compile_md = Path(cfg.root) / "COMPILE_LOCALLY.md"
    if not compile_md.exists():
        compile_md.write_text(COMPILE_LOCALLY_TEMPLATE, encoding="utf-8")

    n_ok = sum(1 for r in results if r["status"] in ("ok", "cached"))
    print("-" * 66)
    print(f"REPORT COMPLETE in {(time.time()-t0)/60:.1f} min: {n_ok} figures, "
          f"{len(failed)} failed, {len(sections)} sections, {len(tables)} tables")
    print(f"Master document: {main_tex}")
    sys.exit(1 if failed else 0)


def _experiment_cmd(cfg, quick=False):
    models = "gbr" if quick else cfg.raw.get("experiment", {}).get("models", "gbr,fpt")
    epochs = 3 if quick else int(cfg.raw.get("experiment", {}).get("epochs", 30))
    return [sys.executable, str(REPO / "hpc" / "src" / "run_pipeline.py"),
            "--input", str(Path(cfg.data_csv)),
            "--output", str(Path(cfg.results_dir)),
            "--model", models, "--epochs", str(epochs)]


def temp_synthetic_for_quick():
    import tempfile
    from data_access import _synthetic_csv
    tmp = Path(tempfile.mkdtemp(prefix="report_quick_"))
    return _synthetic_csv(tmp / "syn.csv")


COMPILE_LOCALLY_TEMPLATE = """# Compiling the report locally

`main.tex` is the master document. Generation happens on Bunya (no LaTeX there);
compilation happens on YOUR machine with any modern TeX distribution.

## Prerequisites

* TeX Live 2023+ (Linux/macOS: `sudo apt install texlive-full` or MacTeX)
  or MiKTeX on Windows
* The following packages (all in texlive-full / MiKTeX core):
  `geometry`, `graphicx`, `booktabs`, `pgfplots`, `hyperref`

## Steps

1. Copy the whole `reports/` directory to your machine (paths are relative —
   `main.tex` references `sections/`, `figures/`, `tables/`).
2. Compile:

   ```bash
   cd reports
   pdflatex main.tex        # first pass (refs/toc)
   pdflatex main.tex        # second pass (resolves \\listoffigures etc.)
   ```

3. Open `main.pdf`.

## Notes

* Vector plots (line/scatter/bar/hist) are real PGFPlots code
  (`pgf_writer.py`); raster plots embed their PNG via `\\includegraphics`.
* If `pgfplots` complains about `table[row sep=\\\\]`, ensure the `.tex` files
  were generated by this repository's `pgf_writer.py` (compat level 1.18 is set
  in `main.tex`).
* Figure labels are `fig:<name>`; tables `tab:leaderboard`,
  `tab:autodiscovery`.
"""


if __name__ == "__main__":
    main()
