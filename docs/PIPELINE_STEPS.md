# Pipeline Steps — `hpc/src/run_pipeline.py`

Step-by-step reference for the HPC pipeline (the single source of truth for
model execution). Section names mirror the source file's section headers.
Run with `--mode train` (default) or `--mode predict`; see the usage block at
the top of `run_pipeline.py` and `README.md` for full CLI examples.

> **Note on the forecast horizon (off-by-one, preserved on purpose):**
> `WHTH_target[t] = WHTH[t+1]` (one 2h step ahead), and `SeqDataset` targets
> row `s + 48` of a window starting at `s`. The forecast is therefore for
> `WHTH[s+49]` — i.e. **4 h ahead of the last context row**. This matches the
> original benchmark exactly; don't "fix" it without re-benchmarking.

---

## DATA LOADING

**Function:** `load_and_impute(data_path, log, station_filter=None, no_impute=False,
impute_max_gap=12, no_qc_filter=False)`

1. Reads the CSV (`low_memory=False`, empty strings → NaN), converts `TIME`
   to datetime, sets it as the index, sorts chronologically.
2. **QC filtering** (v2.1): rows with `WHTH_quality_control ∈ {2,3,4}`
   (bad / probably bad / raw) are dropped and counted; disable with
   `--no-qc-filter`.
3. **Mooring identity** — `assign_moorings()` (v2.1, shared module
   `hpc/src/moorings.py`): complete-linkage clustering (`fclusterdata`,
   `MOORING_TOL_DEG = 0.01°` ≈ 1 km) of rounded 3-dp coordinate pairs merges
   GPS micro-variants (deployment drift) into physical moorings.
   `station_key` is the int mooring id; `station_label` is
   `m{id}_{lat:.3f}_{lon:.3f}`. **DEPTH is not part of identity** — it is a
   time-varying measurement and stays a feature. The mooring table (id,
   centroid, rows, WHTH coverage) is logged so the grouping is auditable.
   - Rows with NaN coordinates → `no_coords` sentinel.
   - The merged dataset clusters into 7 moorings; 3 of them (southern QLD)
     have zero WHTH records and contribute nothing to training.
4. **Duplicate removal** (v2.2): duplicate (TIME, mooring) rows — caused by
   coordinate rounding collapsing distinct deployments — are dropped before
   resampling, keeping the best-QC row.
5. **Optional `--station "LAT LON [DEPTH]"` filter**: maps the given point
   through the same clustering (DEPTH argument accepted but ignored, with a
   NOTE); exits with the available mooring list if nothing matches.
   Reproduces the original single-station regime.
6. **Gap-aware imputation** (v2.1, replaces the whole-year synthesis):
   - Per mooring, resample WHTH to 2h and find NaN stretches (empty bins)
     that are **interior** (data on both sides) and ≤ `--impute-max-gap`
     bins (default 12 = 24 h). Long gaps (deployments) are left alone;
     disable entirely with `--no-impute`.
   - Reference statistics: station's 2011–2014 monthly stats → station
     all-years → global 2011–2014 fallback (`_monthly_ref_stats`).
   - Synthetic value: `max(0.03, mu_monthly + 0.6 * sigma_monthly * N(0,1))`
     (seed 42). **All feature columns** are synthesized (`_synthetic_row`:
     WWSH, SWSH, WPPE, WPTH, WPMH, WPTE, WHTE, WMSH, WWPP, SWPP + direction
     station-medians) so imputed rows survive feature engineering, and rows
     carry their mooring's key/label.
   - Synthetic rows only fill bins real rows don't occupy — no bin
     contamination. Counts reported in `results.json["config"]`
     (`n_imputed`, `imputed_fraction`).

## FEATURE ENGINEERING

**Functions:** `_engineer_station_block(sub, log)` → `engineer_features(df, log)`

Runs **per station block** so lags/rolling stats never cross station
boundaries, then concatenates blocks in station-major order. Per block:

1. Resample to **2h** cadence (mean).
2. **delta_H** — wave-spread differential:
   `delta_H = ((WHTE - WHTH) / WMSH).clip(-0.5, 2.0)`; falls back to the
   constant `0.3077` if WHTE/WMSH are absent. WHTE/WMSH are then dropped
   (collinearity/leakage isolation).
3. **Direction features** — sin/cos of `WPDI, WWPD, SWPD` plus binary
   `*_present` flags (v2.2) so "missing direction" is not encoded as north.
4. **Temporal features** — `hour_sin/cos`, `doy_sin/cos` (cyclical).
5. **Lags** — `WHTH_lag{1,2,3,6,12,24}`.
6. **Rolling statistics** (causal: `shift(1)` before `rolling`):
   `WHTH_roll_mean_6h` (3-step), `WHTH_roll_std_12h` (6-step),
   `WHTH_roll_max_24h` (12-step).
7. **Target** — `WHTH_target = whth_2h.shift(-1)`.
8. **Station features** — `LATITUDE`, `LONGITUDE` block medians
   (DEPTH was already in `FEATURE_BASE`).

Returns `(feats_df, feat_cols, whth_ref, blocks)`:
- `feats_df` — NaN-dropped feature rows (+`station_key`/`station_label`);
- `feat_cols` — the 35-column feature list (persisted for predict mode);
- `whth_ref` — 2h-resampled WHTH aligned to `feats_df` rows (used as the
  physics "current" value);
- `blocks` — `(start_row, end_row_excl, station_label)` per station.

**Split & scaling** (in `main`):
- Chronological **80/10/10** split with `BUFFER = 48` rows (~4 days) between
  train/val and val/test (temporal-leakage isolation).
- **Station-aware, time-contiguous windows** (v2.1) —
  `valid_window_starts(blocks, a, b, index, max_step_h=3.0)`: a window start
  is valid only if rows `s..s+47` all lie inside one mooring block, inside
  the split range, **and every consecutive step inside the window is ≤ 3 h**
  (2h cadence + tolerance, via `sliding_window_view` over a gap mask). The
  48-step window is now genuinely a 4-day contiguous span. `SeqDataset`
  accepts an explicit `valid` list of starts (backward compatible with the
  legacy contiguous mode). Train mode logs a "Window contiguity check"
  verification line.
- `StandardScaler` fit on train only; `scaler.pkl` + `feature_cols.json`
  saved to `checkpoints/` for predict mode.

## PHYSICS CORRECTION

**Function:** `physics_correct(whth_pred, peak_period, depth, whth_current)`
(vectorized over arrays since v2.3; scalar API preserved)

Applied to every prediction (training evaluation **and** predict mode).
Returns `(corrected_value, n_violations)`. Four constraints, in order:

| # | Constraint | Rule | Applies when |
|---|-----------|------|--------------|
| 1 | Non-negativity | `H ← 0` if `H < 0` | always |
| 2 | Stokes steepness | `H ← (1/7)·g·T²/(2π)` if `H` exceeds it | `peak_period > 0.5 s` (WPPE) |
| 3 | McCowan depth breaking | `H ← 0.78·depth` if `H` exceeds it | `depth > 0` (DEPTH) |
| 4 | Temporal smoothness | clamp to `whth_current ± 1.5 m` | `whth_current` given |

- `whth_current` = the observed WHTH 2 h before the target time
  (`whth_ref[start + SEQ_LEN]` for windows; the aligned `whth_ref` row for
  GBR's per-row predictions).
- Since the migration, Stokes/McCowan use **real per-sample WPPE and DEPTH**
  (previously they never fired during evaluation). Violation counts are
  logged per model run and stored per row in `predictions.csv`.

## MODEL: FastPatchTransformer

**Class:** `FastPatchTransformer` — **Function:** `train_fpt(...)`

Lightweight CPU/GPU-friendly transformer for continuous sequences.

- **Input:** `(B, 48, n_feat)` → reshaped to `(B, 4, 12·n_feat)` patches →
  linear projection to `d_model = 256`.
- **Encoder:** positional encoding + `TransformerEncoder`
  (4 layers, 8 heads, GELU, dropout 0.2).
- **Readout:** learned patch pooling — weights `linspace(0.1, 0.5)` over the
  4 patches passed through `softmax` — then head `256 → 128 → 1`.
- **Training:** AdamW (`lr=1e-3`, weight decay `1e-4`), MSELoss, gradient
  clipping 1.0, `ReduceLROnPlateau` (factor 0.5, patience 5), early stop at
  patience 10. `--epochs` (default 80) and `--batch_size` (default 128).
- **Checkpoints (atomic, v2.1):** `fpt_epoch.pt` (full:
  model+optimizer+scheduler, every epoch) and `fpt_best.pt` (best
  state_dict) in `checkpoints/`, written via `_atomic_save` (temp file +
  `os.replace` — a walltime kill can't corrupt them).
- **Resume (v2.1):** if `fpt_epoch.pt` exists, training resumes from
  `epoch+1` with the saved optimizer/scheduler/best-val (guarded, falls back
  to from-scratch on any error). The final best-checkpoint load is likewise
  guarded ("using final weights" fallback).

## MODEL: Gradient Boosting

**Function:** `train_gbr(...)` — `GradientBoostingRegressor` (sklearn)

- **Hyperparameter search:** `RandomizedSearchCV` over
  `n_estimators {300,500,700}`, `max_depth {4,5,7}`,
  `learning_rate {0.01,0.03,0.05}`, `subsample {0.7,0.8,1.0}`,
  `min_samples_leaf {5,10,20}` — 15 iterations, **TimeSeriesSplit**
  3-fold CV (v2.2: no future→past validation leakage),
  `neg_root_mean_squared_error`, seed 42.
- **Prediction style:** per **row** — the model predicts every feature row;
  physics correction is applied per row with that row's
  WPPE/DEPTH/`whth_current`. Headline metrics are reported on the **window
  target rows** (same basis as FPT/Llama/Persistence, v2.2); the row-wise
  RMSE/R2 are logged as a secondary line.
- **Artifacts:** `gbr_model.pkl` (joblib — persisted for predict mode;
  the original code never saved the GBR model) and
  `feature_importance.csv` (feature importances, sorted descending) in
  `checkpoints/`.

## MODEL: Llama-3.1-8B + QLoRA

**Functions:** `build_pllama(n_feat, hf_token, device, log)` (shared by train
and predict) — `train_llama(...)`

- **Load:** `meta-llama/Llama-3.1-8B` in **4-bit NF4** (bfloat16 compute,
  double-quant), `device_map={"": 0}` (all modules pinned to one GPU — MIG
  safe). transformers v5 `dtype=` with v4 `torch_dtype=` fallback. Auth via
  `--hf_token` or the `HF_TOKEN` env var.
- **LoRA:** `r=8, alpha=16, dropout=0.1` on `q_proj, k_proj, v_proj, o_proj`
  (~0.5% trainable weights); base weights frozen after wrapping.
- **PatchLlamaRegressor wrapper:** patch projection `(4, 12·n_feat) → 4096`,
  learned positional embeddings, LayerNorm, Llama forward on
  `inputs_embeds` (no tokens — the patch embedding IS the input), mean-pool
  of the last hidden state, head `4096 → 256 → 1`. Wrapper layers are
  explicitly moved to the GPU (the original code hit a CPU/cuda mismatch).
- **Training:** AdamW (`lr=1e-4`, weight decay `1e-3`), MSELoss, gradient
  clipping 1.0, `CosineAnnealingLR`; ceiling `--epochs` (default 50 for
  Llama), early stop (patience 5) only after epoch 10. `--llama_batch_size`
  (default 4).
- **Checkpoint:** `pllama_best.pt` saves **trainable weights only**
  (`_trainable_sd`) — full quantized state dicts break bitsandbytes resume.
  A previous run resumes from this file (epoch + best-val restored); a
  legacy-format file loads weights without epoch info.
- **Failure handling:** any load/train error is caught, root cause logged,
  and Llama is skipped (`NaN` metrics) without killing the job.

## PREDICT MODE

**Function:** `run_predict(args, LOG, ckpt_dir, device)` — `--mode predict`

1. **Fail-fast artifact checks** — requires `scaler.pkl`,
   `feature_cols.json`, and the model file for `--model fpt|gbr|llama`
   (`all` is rejected). The live feature column list must **exactly** match
   `feature_cols.json` (extra/missing columns are listed) and
   `scaler.n_features_in_` must match — catches training-on-different-data
   mistakes.
2. Loads data + features (same path as train, incl. `--station`), scales,
   and predicts:
   - `gbr`: per row at `start + SEQ_LEN - 1` (matches training semantics);
   - `fpt`: `FastPatchTransformer` from `fpt_best.pt`, per window;
   - `llama`: `build_pllama` + trainable-weights load of `pllama_best.pt`,
     per window.
3. Applies `physics_correct` per forecast with real WPPE/DEPTH/`whth_current`.
4. Writes **`predictions.csv`** to `--output`:

   | Column | Meaning |
   |---|---|
   | `TIME` | timestamp the forecast is for |
   | `station` | station label |
   | `LATITUDE` / `LONGITUDE` / `DEPTH` | station metadata |
   | `WHTH_pred_raw` | model output |
   | `WHTH_pred_corrected` | after physics correction |
   | `n_violations` | number of physics constraints violated |

   Rows with no valid window (the first/last `SEQ_LEN` rows of each station
   block act as context only) are excluded by construction and logged.

## MAIN

**Function:** `main()` — entry point, `--mode train` (default) or
`--mode predict`.

```
--input CSV                (required) dataset path
--output DIR               (required) results directory
--checkpoint_dir DIR       default: --output/checkpoints
--mode train|predict       default: train
--model all|fpt|gbr|llama  train: any (default all); predict: fpt|gbr|llama
--station "LAT LON [DEP]"  optional single-mooring filter (DEPTH ignored)
--no-impute                disable short-gap imputation entirely
--impute-max-gap N         max empty 2h-bin gap to impute (default 12 = 24 h)
--no-qc-filter             keep rows with WHTH_quality_control in {2,3,4}
--epochs N                 FPT ceiling (train); Llama ceiling (train)
--batch_size N             FPT batch size
--llama_batch_size N       Llama batch size
--seed N                   training RNG seed (default 42)
--config FILE.json         hyperparameter overlay (epochs, batch sizes,
                           impute_max_gap, seed, split, buffer); CLI wins
--predict-from ISO         predict mode: keep windows forecasting on/after
                           this timestamp (rolling forecasts)
--hf_token TOKEN           HuggingFace token (Llama only — prefer the
                           HF_TOKEN env var; never on a SLURM command line)
```

**Flow (train):** preflight import check (HF packages optional → Llama
skipped with a warning) → `load_and_impute` → `engineer_features` → 80/10/10
split + `BUFFER=48` → station-aware window starts per split (fatal if any
split has zero valid windows) → scaler fit + artifact save → persistence
baseline (per window) → selected models → physics-corrected metrics.

**Outputs:**

| Location | Contents |
|---|---|
| `--output/results.json` | per-model `{rmse, r2}` (+ Persistence), `per_station` metrics, `config` (mode, model, station filter, station count, n_features, split/window sizes) |
| `--output/predictions.csv` | predict mode forecasts |
| `--output/pipeline.log` | timestamped session log (train and predict append) |
| `--checkpoint_dir/*.pt` | `fpt_epoch.pt`, `fpt_best.pt`, `pllama_best.pt` |
| `--checkpoint_dir/*.pkl` | `scaler.pkl`, `gbr_model.pkl` |
| `--checkpoint_dir/feature_cols.json` | feature column contract |
| `--checkpoint_dir/feature_importance.csv` | GBR importances |

**Flow (predict):** dispatches to `run_predict` before any training; a
predict session appends to the same `pipeline.log`.
