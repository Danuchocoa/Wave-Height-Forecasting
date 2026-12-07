# Colab builds

Standalone notebook snapshots of the pipeline for Google Colab:

| Notebook | Purpose |
|---|---|
| `IMOS_pipeline_colab.ipynb` | writes the pipeline sources to `/content/imos`, then runs the pre-flight ladder, training and reporting against `MyDrive/cleaned_data_merged.csv` |
| `IMOS_eval_colab.ipynb` | evaluation only: reads the Drive outputs and reports RMSE / R² / accuracy per model |

They are generated from the repository by `scripts/build_colab_notebook.py` and
`scripts/build_eval_notebook.py`, which copy `hpc/src/`, `hpc/reporting/` and the
Colab-adapted checks in `scripts/colab/` into notebook cells.

> **Legacy.** These snapshots predate the multi-model experiment driver
> (`hpc/src/run_experiments.py`) and target the earlier single-pipeline CLI. Use
> them to read or re-run old experiments; for the current protocol train with
> `hpc/src/run_experiments.py` on a GPU machine (see the top-level README).
