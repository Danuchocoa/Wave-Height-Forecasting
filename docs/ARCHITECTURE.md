# Architecture

How the study is wired, stage by stage. Every claim here maps to code in
[`hpc/src/`](../hpc/src) or [`scripts/`](../scripts); the picture in
[`assets/pipeline.png`](assets/pipeline.png) is the same flow for slides.

```mermaid
flowchart LR
    subgraph A["1 · Archive repair"]
        A1[Five IMOS NMN exports] --> A2[Merge and deduplicate]
        A2 --> A3[QC filter: flags 2, 3, 4]
        A3 --> A4[Mooring recovery<br/>complete linkage on lat/lon]
        A4 --> A5[Gap-aware imputation<br/>mooring climatology]
    end
    subgraph B["2 · Leak-free representation"]
        B1[DataGuard features<br/>causal, per mooring] --> B2[Valid windows<br/>q = 48, gaps <= nu]
        B2 --> B3[Chronological split<br/>80/10/10 + buffer]
        B3 --> B4[Patch tokens<br/>4 x 12 steps]
    end
    subgraph C["3 · Learners"]
        C1[Persistence / GBR / FPT]
        C2[Patch-Llama<br/>4-bit NF4 + LoRA]
        C3[Qwen3-8B, Gemma-3-4B,<br/>Ministral-3-8B]
        C4[Shared training protocol]
    end
    subgraph D["4 · Feasibility and evaluation"]
        D1[Physics correction<br/>feasible set] --> D2[RMSE, R2, accuracy]
        D2 --> D3[Ablations]
        D2 --> D4[Efficiency]
    end
    A5 --> B1
    B4 --> C1 & C2 & C3 & C4
    C1 & C2 & C3 --> D1
```

## Stage 1 — archive repair (`run_pipeline.py`)

| Step | Function | Rule |
|---|---|---|
| Load and merge | `load_and_impute` | exact duplicates removed; near-duplicates on `(time, lat, lon, depth)` keep the best quality score |
| QC | `load_and_impute` | rows whose `WHTH_quality_control` is in `{2, 3, 4}` are dropped (`--no-qc-filter` keeps them) |
| Identity | `moorings.py` | agglomerative clustering with complete linkage over coordinate pairs, cut at tolerance `chi`; depth is a feature, never an identity |
| Imputation | `load_and_impute` | interior gaps up to `--impute-max-gap` bins are filled with `max(delta_min, mu_s + psi * sigma_s * z)`, using the mooring's own seasonal statistics; long deployment gaps are left empty |

## Stage 2 — representation (`run_pipeline.py`)

* **Features** — lags, rolling statistics shifted *before* rolling, direction encoded as
  `(sin, cos)` plus presence flags, and the spread ratio
  `zeta_t = (WHTE - WHTH) / WMSH` that replaces the collinear `WHTE`/`WMSH` channels.
  Everything is computed inside a mooring block, so no lag mixes two moorings.
* **Windows** — a window is `q = 48` consecutive steps, accepted only if all `q - 1`
  gaps are within `nu` and every step sits in one mooring. A window is therefore a
  genuine four-day span at the 2 h cadence.
* **Split** — chronological 80/10/10 with a `b >= q` buffer between segments; the
  scaler is fitted on the training segment only. Random or stratified splits would put
  overlapping windows and future information into the test set.

## Stage 3 — learners (`run_experiments.py`, `models/`)

`run_experiments.py` reads a YAML matrix, prepares the shared data bundle once, caches
it under `outputs/runs/_shared/`, and trains every run through the same trainer
signature:

```python
train(spec, data, device, recorder, log) -> dict | None
```

| Family | Module | Notes |
|---|---|---|
| `decoder_llm` | `models/decoder_llm.py` | patch projection -> frozen quantized backbone (`inputs_embeds`) -> mean pool -> head; `lora: true/false` selects LoRA or a frozen-backbone run |
| `timesfm`, `chronos`, `moirai` | `models/timesfm_model.py`, `chronos_model.py`, `moirai_model.py` | zero-shot / fine-tuned time-series foundation models |
| Patch encoder | `models/patch_regressor.py` | the patch projection and head shared with `decoder_llm`; the local test drives it with a stand-in encoder |

Persistence is computed by `run_pipeline.py` as the no-learning reference. Gradient
boosting and the from-scratch patch transformer (FPT) were run in an earlier phase of
the study, before the trainers were split into this package; their numbers are in the
manuscript, not reproducible from this tree.

`training_logger.py` gives every run a `RunRecorder`: `run.json` (status, hardware,
config), `results.json` (metrics), `epochs.jsonl` (one line per epoch), atomic
checkpoints (`best.pt`, `epoch_{e}.pt`) and `test_predictions.csv` (raw and corrected).
A run counts as complete only when `run.json` says `completed` and `results.json`
exists, so the driver can resume after any interruption.

## Stage 4 — correction and evaluation (`models/__init__.py`)

`evaluate_window_predictions` applies `physics_correct` to the raw forecasts — clamps
for non-negativity, the steepness bound `H/L <= 1/7` with the per-sample peak period,
the depth-breaking bound `H/d <= 0.78`, and the smoothness bound against `y_t` — and
returns both raw and corrected metrics, per-mooring scores, and the violations found.
Reporting reads those files; it never re-trains anything.

## Data contract

`run_pipeline.py` expects one CSV (the output of `scripts/export_for_hpc.py`) with:

```
TIME, WHTH, WHTE, WMSH, WWSH, SWSH, WPPE, WWPP, SWPP, WPTH,
WPMH, WPTE, WPDI, WWPD, SWPD, DEPTH, LATITUDE, LONGITUDE
```

plus the `WHTH_quality_control` flag when QC filtering is on. `export_for_hpc.py`
validates this before the file is written.

## Where the paper's numbers come from

| Paper element | Produced by |
|---|---|
| Table of results | `outputs/runs/*/results.json` |
| Convergence and efficiency figures | `epochs.jsonl` and `run.json` wall-clock fields |
| Ablations | the same driver with `lora: false`, physics on/off, or the architecture variants |
| Physics figures | `test_predictions.csv` (raw, corrected, violations) |
