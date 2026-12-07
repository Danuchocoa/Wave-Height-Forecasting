# Full Project Audit — Data, Cleaning, Imputation, Features, Models, Hyperparameters, Delivery

> **Version 2.3** — all Low findings (N9, S2, P3, M5, D5, D6, O4, O5) are now
> FIXED too; details in **§9c**. Feature count is 35 (added
> `n_samples_in_bin`). Every finding in the issue register (§9/§9) is now
> closed except the two operational validations (first Bunya Apptainer build,
> first GitHub CI run).

> **Version 2.1** — the 8 Critical/High findings (N1–N4, R1–R3, S1) are FIXED.
> Details of every fix with exact line numbers are in **§8b**, and the post-fix
> measured behavior is in **§7b**. Post-fix numbers on the real dataset:
> **7 moorings** (was 285 fragmented keys), **109,464 feature samples** (was
> 4,698 → 23.3×), **107,687 time-contiguous windows** (98.4% of samples,
> 5,061,289 within-window steps with max gap 2.0 h — 0 violations), imputation
> down from 1,113,600 to **2,254** short-gap rows, 3,203 QC-bad rows dropped.
> First real end-to-end train on the fixed pipeline: GBR RMSE 0.2311 m /
> R2 0.5491 on 10,899 test rows (persistence: 0.2951 / 0.2697).

> **Version 2.0** — extends the v1 code audit with an empirical analysis of the real
> dataset (`datasets/cleaned_data_merged.csv`, 68.9 MB, 156,679 rows × 82 cols).
> All dataset numbers below were produced by running the actual pipeline functions
> (`load_and_impute`, `_engineer_station_block`, `engineer_features`,
> `valid_window_starts`) against the real file with the project venv, plus
> independent pandas analyses. Reproduction commands in the Appendix.

---

## 0. Executive Summary

The pipeline code is a credible research prototype, but the **real dataset breaks three
core assumptions it was built on**, and two of those breaks are critical:

| # | Verdict | Finding |
|---|---|---|
| 1 | 🔴 **CRITICAL** | **Station keying fragments 31 physical moorings into 285 pseudo-stations.** DEPTH is a *time-varying sensor reading* (mooring settles, redeploys), not station identity — one mooring splits into up to 79 keys. Consequence: each key's series is a sliver of a sliver; 123 keys have <100 records. |
| 2 | 🔴 **CRITICAL** | **The 48-step "4-day window" is violated by construction.** Windows are built over *post-dropna feature rows*, which are irregularly spaced in time: 19.2% of consecutive steps inside a window are >3 h apart, 5.4% >24 h (max gap 58,564 h inside a window). Only **2 of 285 keys** contain ≥49 consecutive 2 h samples — the pipeline trains on **4,698 rows (4.2% of the 110,637 valid WHTH rows)**, 66% of which come from a single Darwin mooring. |
| 3 | 🟠 **HIGH** | **Imputation explodes the dataset 8.1×** (156,679 → 1,270,279 rows, +1,113,600 synthetic) while being simultaneously useless: every synthetic row is dropped by feature engineering (WWPP/SWPP/WPMH/WPTE are NaN), surviving only as invisible lag-scaffolding for adjacent real rows. Years *absent* from the data are never imputed; scattered gaps are never imputed. |
| 4 | 🟠 **HIGH** | **QC flags are ignored.** 3,199 WHTH rows flagged "bad" (QC=4) plus QC=3/2 rows are fed to training unfiltered. |
| 5 | 🟡 **MEDIUM** | Mixed sampling cadences (2 h, 1 h, 30 min, 10 min, 91 s bursts) are averaged into 2 h bins without regime awareness; missing directions are encoded as *north* (sin 0 / cos 1). |
| 6 | 🟡 **MEDIUM** | This file **cannot reproduce the README benchmark numbers** (single-station regime) — it is the multi-station merged dataset, not the curated single-station series the original pipeline was benchmarked on. |

The v1 code-level findings (28 issues across reliability, security, performance,
maintainability, design, DevOps) remain valid and are preserved in §9.

---

## 1. Dataset Analysis — `datasets/cleaned_data_merged.csv`

### 1.1 Overview

| Property | Value |
|---|---|
| Shape | 156,679 rows × 82 columns |
| Memory (in pandas) | ~112 MB |
| Time range | 2007-09-12 → 2025-11-19 (all timestamps tz-aware UTC) |
| Time parse failures | 0 |
| Dominant cadence | 2 h (21,200 diffs) |
| Other cadences | 1 h (15,275), ~91 s (13,583), ~58.5 min (9,092), 30 min (7,567), 10 min (5,730), ~28.5 min (5,394) |
| Duplicate timestamps (global) | 12,445 (expected — stations share sampling times) |
| Duplicate (TIME, rounded-station-key) rows | **2,724** (collide only after coordinate rounding) |

### 1.2 Schema (82 columns)

- **Wave variables (24)**: WHTH, WHTE, WMSH, WWSH, SWSH, WPPE, WWPP, SWPP, WPTH, WPMH,
  WPTE, WPDI, WWPD, SWPD, WMXH, WMPP, WMPD, VAVH, VAVT, VDIR, SSDS, TEMP, PRES_REL, DEPTH
- **QC flags (24)**: one `*_quality_control` per variable (IMOS semantics: 0=good,
  1=probably good, 2=probably bad, 3=bad, 4=raw/missing)
- **Backup flags (23)**: `*_b` booleans (backup-sensor markers)
- **Metadata**: FID, file_id, geom, NOMINAL_DEPTH
- **Anomaly columns (3)**: `anomaly_score`, `anomaly_flag`, `anomaly_score_z`
  (output of `scripts/step1_llm_cleaning.py` — covers only 138,864 rows; 17,815 NaN,
  i.e. only one source file was cleaned)

### 1.3 Station inventory — the fragmentation problem

| Grouping | Count |
|---|---|
| Moorings (LAT, LON rounded 3 dp) | **31** |
| Pipeline station keys (LAT, LON, DEPTH rounded) | **285** |
| Moorings split into >1 key | 31 (all of them) |
| Keys with <100 records | 123 |

The flagship mooring family (−19.30×, 147.62×) alone is split into **79 keys** across
6 micro-variants of coordinates (−19.306…−19.299, 147.620…147.622 — deployment GPS
drift) × DEPTH values 0–31 m. Examples of what one physical mooring becomes:

```
-19.302 147.620  27.0    57 rows    2015-03 → 2018-03
-19.302 147.620  28.0  1,903 rows    2015-03 → 2018-04
-19.302 147.620  29.0  2,796 rows    2015-03 → 2018-04
-19.302 147.620  30.0    848 rows    2015-03 → 2018-04
-19.302 147.621  28.0    633 rows    2016-03 → 2016-09     (same mooring, GPS drift)
```

DEPTH varies over time because instruments settle, get redeployed, or report
slightly different reference depths — it is a **feature, not an identity**.

### 1.4 Temporal structure

- Coverage is **deployment-based**: most keys span 1–3 years of scattered samples
  inside an 18-year archive (e.g., the cape keys: 2011–2012 only).
- Consecutive-run analysis (gaps >3 h break a run) at the current keying:
  - **2 of 285 keys** have a run ≥49 bins (minimum for one 48-step window)
  - only **3,365 of 110,637 WHTH-valid rows** live in such runs
  - the best runs: Darwin (−12.344, 130.715, NaN-depth) = 1,114 bins;
    (−12.338, 130.696, 26) = 499 bins; the flagship's best run = **44 bins**
- 44,023 rows sit in station-year cells with records but **zero** WHTH.

### 1.5 Missingness (key columns)

| Column | % missing | Notes |
|---|---|---|
| WMPD, VAVH, VAVT, WMPP, WMXH | 83–95% | effectively unusable |
| SSDS, VDIR, TEMP, PRES_REL, NOMINAL_DEPTH | 73–75% | unusable as features |
| **WHTH, WHTE, WMSH, WPTH, WPTE, WPMH** | **29.39%** (46,042 rows) | the target family |
| WWSH, WPPE | 29.28% | |
| WPDI, WWPD, SWPD | 29.3% | handled via sin/cos of 0 (see §4) |
| DEPTH | 1.2% (1,810 rows) | pipeline fills with medians |

Co-missingness: WHTH, WHTE, WMSH are missing on *exactly the same rows* — the QC
columns have 42,151 NaN rows matching the missing wave rows. So gaps are
sensor-deployment outages, not random dropout.

### 1.6 WHTH distribution & sanity

- count 110,637 | mean 0.783 m | std 0.468 | min 0.0 | max 7.72 m
- 0 negatives; 320 exact zeros; 2,984 IQR outliers; no physically impossible values
- **QC distribution**: 0: 65,246 (good), 1: 46,079 (probably good),
  **4: 3,199 (bad/raw)**, 3: 3, 2: 1, NaN: 42,151
- 1,394 rows carry QC=0 but NaN WHTH (flag/value inconsistency worth understanding)

### 1.7 Correlations (justifies the delta_H design)

| Variable | r with WHTH |
|---|---|
| WHTE | **0.996** |
| WMSH | **0.991** |
| WPMH | 0.683 |
| WWSH | 0.677 |
| WPTH / SWSH / WPTE | 0.60 / 0.49 / 0.48 |
| DEPTH | 0.378 (station proxy) |
| WPPE | 0.031 (peak period is height-independent — physically correct) |

WHTE/WMSH are near-collinear with the target — the pipeline's
`delta_H = (WHTE − WHTH)/WMSH` replacement is the right call (avoids target leakage
through two features carrying the answer at r≈1.0).

### 1.8 HPC input contract

All 18 required columns are present — `scripts/export_for_hpc.py` would accept this
file. **The contract is satisfied; the data semantics are not** (see §4–§5).

---

## 2. Audit — Data Cleaning & Preparation

**Verdict: PARTIAL. The merge/dedup pipeline is sound for what it does; what it
doesn't do is what matters.**

What's good:
- Merge: exact-dup removal + near-dup resolution by QC score (best-quality row wins
  per TIME/LAT/LON/DEPTH group) is a sensible, conservative strategy.
- Dtype coercion of wave columns; TIME→datetime with 0 parse failures; empty-string
  →NaN handling.
- The EDA report chain (`merge_and_report.py` → `generate_merged_eda.py`) produces a
  complete, publication-grade report — the data is *understood*.

What's missing or broken:
1. **QC flags are never used to filter.** The pre-migration DataGuard filtered to
   QC ∈ {0,1}; the HPC pipeline filters nothing. 3,199 bad (QC=4) + 3+2 rows flow
   into training. Fix: `df = df[df["WHTH_quality_control"].isin([0,1]) | df["WHTH_quality_control"].isna()]` on load (configurable), and reconcile the 1,394 QC=0-but-NaN rows.
2. **Residual duplicate collisions after rounding**: 2,724 rows share
   (TIME, rounded-LAT, rounded-LON, rounded-DEPTH). The pipeline's
   `resample("2h").mean()` silently averages them — two deployments' values merge.
   Fix: drop or keep-first within the rounded key at load time, and log the count.
3. **The 1-minute timestamp offset.** Real records sit at `:59:00` (e.g.
   `14:59:00`), synthetic imputation rows at `:00:00` — both fall in the same 2 h
   bin, so `resample().mean()` **averages real and synthetic rows together** in
   shared bins (silent contamination whenever imputation touches a year that still
   has real rows).
4. **Anomaly columns are partial and unused.** `anomaly_flag` marks 7,343 rows
   (4.7%) from *one* cleaned source file; the other 17,815 rows have no score. The
   pipeline neither consumes nor regenerates them — dead weight in the schema, or an
   opportunity (use as a training-time sample weight / filter where available).
5. **Mixed cadences are not reconciled.** 10-min, 30-min, 1-h and 2-h regimes are
   mean-averaged into 2-h bins; a bin with twelve 10-min samples gets equal weight to
   a bin with one 2-h sample, and the regimes themselves may differ in sensor mode.

---

## 3. Audit — Data Imputation

**Verdict: BROKEN FOR THIS DATASET. Empirically: +1,113,600 synthetic rows (8.1×
growth) that feature engineering then deletes; no fill of the gaps that actually
matter.**

Measured behavior (real pipeline functions, real file):

| Step | Result |
|---|---|
| Rows after `load_and_impute` | 1,270,279 (from 156,679) — 256 station-year cells trigger |
| Rows after `engineer_features` | **4,698** — 96.2% of everything dropped |
| Synthetic rows surviving FE | **0** (WWPP, SWPP, WPMH, WPTE are NaN in imputed rows → row-wise `dropna` kills them) |

Why this happens:
- A station-year cell triggers imputation when it has *any* records and *zero* valid
  WHTH — even a cell with 37 rows triggers a **full 4,380-row year** (2007–2025 is
  hardcoded; 4,380 = 365.25×12 2-h steps). 44,023 real rows trigger 1.11 M synthetic
  ones.
- Years **entirely absent** from a station's record are never imputed (the original
  single-station gap-filling intent), and scattered within-year gaps are never
  imputed — so the 29.4% real missingness is untouched.
- The only observable effect of the synthetic rows is **lag scaffolding**: rows of
  real data adjacent to synthetic stretches pass the lag-24/NaN filter that sparse
  real rows fail. That "help" is what produces most of the 4,698 surviving samples —
  and it corrupts window semantics (see §4).
- `np.random.seed(42)` is fixed, so results are reproducible — but there is no
  `--no-impute` flag, no per-station imputed-fraction report, and no way to separate
  real from synthetic influence in `results.json`.

Fix direction (design, not code): replace year-granularity synthesis with
gap-aware imputation (only fill runs of missing bins, capped in length), synthesize
ALL 18 contract columns (or explicitly drop non-synthesizable features), add
`--no-impute` + `--impute-max-gap N`, and record `n_imputed` in `results.json`.

---

## 4. Audit — Feature Engineering

**Verdict: THE FEATURE MATH IS FINE; THE WINDOW SEMANTICS ARE BROKEN. Two critical
issues.**

### 4.1 Station keying (CRITICAL — fix first)

`(LAT, LON, DEPTH)` as identity produces 285 pseudo-stations from 31 moorings. Depth
is a time-varying measurement. Consequence chain: fragmented keys → tiny blocks →
fewer valid windows → the 80/10/10 split operates on fragments rather than moorings →
per-station metrics report on pseudo-stations nobody cares about.

Fix: identity = mooring, e.g. rounded `(LAT, LON)` at 2–3 dp **or** a spatial
clustering (e.g. 200 m radius) that merges deployment drift; keep DEPTH as a feature
(already in FEATURE_BASE). This single change would multiply usable window counts by
an order of magnitude for the flagship mooring.

### 4.2 Window contiguity (CRITICAL)

`valid_window_starts` enforces *block membership*, not *time contiguity*. Windows are
built over post-dropna rows, which are irregularly spaced: 19.2% of consecutive steps
inside windows are >3 h apart; 5.4% >24 h; observed max gap inside a window is
58,564 h (6.7 years). A "48-step = 4-day" window can span months. The temporal
features (hour/doy) and lag semantics assume otherwise.

Measured outcome on the real file: 4,698 samples, 3,884 windows, from 13 keys —
66% Darwin mooring, 34% flagship; every non-Darwin window spans days-to-years.
A train run would technically complete but would be training on pseudo-sequences.

Fix: `valid_window_starts` must additionally require consecutive 2-h spacing
(`df.index` diff ≤ 3 h for all 48 steps) — i.e., windows only over true runs. Then
confront the real question: with only ~3,365 rows in true runs, the *data* needs
either gap-aware imputation or a re-sequencing strategy (e.g. day-of-year aligned
windows), which is a research decision, not a patch.

### 4.3 Other findings

- **Missing direction → north**: `sin/cos` of `fillna(0)` encodes "no WPDI data" as
  0° direction. With 29.3% missing direction data this injects a systematic signal.
  Fix: add a `WPDI_present` binary feature (or fill with station-median direction).
- **delta_H fallback**: the constant 0.3077 for stations lacking WHTE/WMSH is a
  dataset-level constant with no per-station justification; at least log how many
  rows rely on it.
- **lag-24 warm-up cost**: the first 24 bins of every block are dropped; with 285
  fragmented blocks that's thousands of wasted rows — another reason to fix 4.1.
- **Scaling**: `StandardScaler` fit on train only — correct. LAT/LON as features are
  arbitrary constants per block — harmless but uninformative after scaling;
  a mooring-id embedding would carry more signal for pooled training.

---

## 5. Audit — Model Selection & ML Algorithms

**Verdict: reasonable research stack; the benchmark numbers can't be reproduced with
this dataset, and evaluation bases are inconsistent.**

| Model | Assessment |
|---|---|
| **Persistence** | Correctly implemented as a windowed baseline (previous valid value). Note: with the contiguity bug, "previous value" is often days old — the baseline is inflated, not the models. |
| **FastPatchTransformer** | Sound small-model design (patch projection → encoder → learned pooling → head). 48×31 → 4 patches is a clean inductive bias for a 4-day window. No seeds, no resume — reliability gaps (§9). |
| **GradientBoosting** | Strong tabular baseline; the RandomizedSearchCV grid is sensible. **Two flaws:** (1) default KFold CV on time-ordered data leaks future→past (fold 1 trains on later data); use `TimeSeriesSplit`. (2) GBR is evaluated on all test *rows* while FPT/Llama/Persistence use *windows* — the RMSEs in the same `results.json` are not comparable. |
| **Llama-3.1-8B + QLoRA** | The patch-embedding-as-token trick is the project's core contribution and is implemented carefully (4-bit NF4, LoRA r=8/α=16 on q/k/v/o, trainable-only checkpoints, guarded resume). Research risk: 8B parameters on ~4.7k usable samples (or ~3.4k with contiguity enforced) is extreme; expect the GBR to win on this data volume. |
| **Physics correction** | The 4 constraints are correctly derived (Stokes H≤(1/7)·gT²/2π, McCowan H≤0.78d, non-negativity, |ΔH|≤1.5 m/2 h) and now use real per-sample WPPE/DEPTH. Two notes: the 1.5 m/2 h smoothness clamp is applied against the *observed* current, not the previous *corrected* forecast (right for eval, but in true forecasting you'd chain corrections); and corrections are counted but the count's distribution per station is not reported. |

**Benchmark-comparability finding (new, data-driven):** the README results
(Persistence 0.2413 / FPT 0.2055 / GBR 0.1985) were produced by the original
single-station pipeline on a curated continuous series. This merged file cannot
reproduce them: even `--station "-19.3 147.62 28"` yields a key whose longest
contiguous run is below the 48-step minimum. Label the benchmark table with the
dataset it came from, or regenerate it.

---

## 6. Audit — Hyperparameter Selection

| Item | Assessment |
|---|---|
| FPT: lr 1e-3, wd 1e-4, AdamW, ReduceLROnPlateau(0.5, 5), ES 10, grad-clip 1.0 | Standard, defensible. |
| Llama: lr 1e-4, wd 1e-3, Cosine T_max=epochs, ES 5 after epoch 10 | Standard for QLoRA. |
| GBR grid: 300/500/700 × depth 4/5/7 × lr 1/3/5e-2 × subsample .7/.8/1.0 × leaves 5/10/20, 15 iters | Reasonable; **swap default KFold for TimeSeriesSplit** (leakage). |
| Split 80/10/10 + BUFFER 48 | Right idea; applied to station-rows not the time axis (see D1 in §9) and BUFFER=48 was derived for 2-h cadence — the buffer must be enforced in *time*, not rows, once contiguity is fixed. |
| Seeds | GBR seeded (42); imputation seeded; **torch not seeded** → FPT/Llama non-reproducible. |
| `--epochs/--batch_size` | Wired into trainers post-migration ✓ (were dead flags). |
| No tuning infrastructure | No experiment tracking, no trial bookkeeping — every variant run is manual. For a research repo, a `config` block in results.json + a runs/ folder would pay for itself quickly. |

---

## 7. Audit — What the pipeline actually does with this file (measured)

```
BEFORE the v2.1 fixes:
datasets/cleaned_data_merged.csv           156,679 rows, 31 coordinate pairs
  └─ load_and_impute (13 s)                1,270,279 rows (+1,113,600 synthetic)
  └─ engineer_features                     4,698 samples, 25 blocks
       ├─ surviving rows: 66% Darwin (−12.3×), 34% flagship (−19.3×)
       └─ 3,884 windows (tr 3,350 / va 261 / te 273) — 82.7% of samples
             ├─ 19.2% of within-window steps > 3 h apart
             └─ windows from only 13 of 292 keys

AFTER the v2.1 fixes (same file, same venv):
  └─ load_and_impute (1 s)                 155,730 rows (+2,254 short-gap rows;
                                           3,203 QC-bad rows dropped)
  └─ engineer_features                     109,464 samples, 4 mooring blocks
       ├─ m04 flagship (−19.302,147.621): 45,146 samples, 44,522 windows
       ├─ m02 Darwin (−12.344,130.714):   41,658 samples, 19,573 windows
       ├─ m01 (−12.108,130.586):          11,608 samples, 11,416 windows
       └─ m03 (−12.338,130.697):          11,052 samples, 10,764 windows
       └─ 107,687 windows (tr 86,275 / va 10,658 / te 10,754) — 98.4% of samples
             ├─ 0 of 5,061,289 within-window steps > 3 h (max 2.00 h)
             └─ mooring-clustered blocks; no cross-mooring windows

First real train on the fixed pipeline (--model gbr, CPU, 23 min):
  GBR RMSE=0.2311 m R2=0.5491 (persistence 0.2951 / 0.2697) on 10,899 test rows

AFTER the v2.2 medium fixes (same file, same venv):
  └─ load_and_impute           152,991 rows (2,739 duplicate TIME/mooring
                               rows dropped keeping best QC; 2,244 short-gap
                               imputed; 3,203 QC-bad dropped)
  └─ engineer_features         109,426 samples, 34 features (3 new direction
                               presence flags), 4 mooring blocks
  └─ windows                   107,601 (98.3%), contiguity 0 of 4,051,212
                               steps > 3 h (max 2.00 h)
  └─ v2.2 real train (TimeSeriesSplit, window-based GBR metrics):
                               GBR RMSE=0.2309 m R2=0.5531
                               (persistence 0.2949 / 0.2708)

AFTER the v2.3 low fixes (same file, same venv):
  └─ engineer_features         109,426 samples, 35 features (n_samples_in_bin
                               added), 4 mooring blocks — windows and
                               contiguity unchanged (107,601, 0 violations)
  └─ v2.3 real train (GBR, CPU, 43 min): RMSE=0.2303 m R2=0.5553 (window
                               basis) — consistent with v2.2; split_by_mooring
                               in config shows mooring m02 carries val+test
                               (the documented global-split caveat, D1)
```

The 4-day-window assumption is now true by construction, the flagship mooring
is the largest data source (45k samples), and 23.3× more data reaches the
models (109,464 vs 4,698 samples). The three southern QLD moorings contribute
nothing because they have zero WHTH records (documented in §1.3).

---

## 8. New Data-Driven Findings (added to the issue register)

| # | Severity | Problem | Recommended fix | Effort | Status |
|---|---|---|---|---|---|
| N1 | **Critical** | DEPTH-in-key fragments 31 moorings into 285 pseudo-stations; 123 keys <100 rows; per-station windows collapse. | Identity = mooring (rounded LAT/LON 2–3 dp or 200 m clustering); DEPTH stays a feature; log merged-key counts. | 1–2 days | ✅ FIXED v2.1 |
| N2 | **Critical** | Windows built over post-dropna rows ignore time contiguity — 19.2% of within-window steps >3 h (max 58,564 h); "48-step = 4-day" is false for most windows. | Enforce ≤3-h spacing inside `valid_window_starts`; then decide data strategy for the ~3.4k true-run rows (gap-aware imputation / re-sequencing). | 1 week (incl. research decision) | ✅ FIXED v2.1 |
| N3 | **High** | Imputation synthesizes 1.11 M rows (8.1×) that FE then deletes (missing WWPP/SWPP/WPMH/WPTE); absent years and scattered gaps never imputed; no opt-out. | Gap-aware, length-capped imputation of all contract columns; `--no-impute`; `n_imputed` in results.json. | 1 week | ✅ FIXED v2.1 |
| N4 | **High** | QC flags ignored: 3,199 bad (QC=4) + 5 other bad WHTH rows in training. | Filter QC ∈ {0,1} on load (flag to disable); reconcile QC=0-but-NaN rows. | Quick | ✅ FIXED v2.1 |
| N5 | **Medium** | Real (:59) and synthetic (:00) rows share 2-h bins → resample mean contaminates real values; 2,724 rounded-key duplicate collisions also averaged. | Drop duplicates within key before resample; timestamp-align synthetic rows to the source cadence (:59). | Quick | ✅ FIXED v2.2 (see §9b) |
| N6 | **Medium** | Missing direction encoded as north (sin0/cos1); 29.3% of direction rows. | Add presence flags or station-median fill for directions. | Quick | ✅ FIXED v2.2 (see §9b) |
| N7 | **Medium** | This dataset cannot reproduce the README single-station benchmark (flagship longest run 44 < 48). | Relabel the benchmark table with its source dataset; regenerate on the current data once N1/N2 land. | Quick | ✅ FIXED v2.2 (see §9b) |
| N8 | **Medium** | Anomaly columns cover only 138,864/156,679 rows and are unused. | Decide: run step1 on the merged data (expensive) or drop the columns from the HPC contract. | 1–2 days | ✅ FIXED v2.2 (dropped from the HPC contract in the adapter; kept in merged_wave_data.csv) |
| N9 | **Low** | Mixed cadences (91 s bursts to 2 h) averaged without regime flags; WPPE r=0.03 with WHTH (fine), DEPTH r=0.38 acts as station proxy. | Add per-row `n_samples_in_bin` feature during resample (cheap, informative). | 1–2 days | ✅ FIXED v2.3 (see §9c) |

## 8b. High-Severity Fixes Applied (v2.1) — what changed and where

All line numbers refer to the current files (2026-09-01).

### ✅ N1 — Mooring-level station identity (Critical)
`hpc/src/run_pipeline.py`
- `MOORING_TOL_DEG = 0.01` constant — `hpc/src/run_pipeline.py:159`
- `assign_moorings(df, log)` — complete-linkage clustering (`fclusterdata`) of
  rounded 3-dp coordinate pairs into moorings; DEPTH excluded from identity;
  logs the auditable mooring table (id, centroid, rows, WHTH coverage) —
  `hpc/src/run_pipeline.py:171-226` (cluster call at line 200, table log at 218)
- `station_key` is now an int mooring id; `station_label` = `m{id}_{lat:.3f}_{lon:.3f}`
- `--station` filter maps the given point through the same clustering; DEPTH
  argument accepted but ignored with a NOTE — `hpc/src/run_pipeline.py:277-295`
- Adapter keeps an identical clustering copy — `scripts/export_for_hpc.py:48-70`
  (import at 29, constant at 43, filter usage in `main`)
- Result: 285 fragmented keys → **7 moorings** on the real dataset (4 with WHTH;
  the 3 southern QLD moorings have zero WHTH rows and correctly contribute nothing).

### ✅ N2 — Time contiguity enforced inside windows (Critical)
- `WINDOW_MAX_STEP_H = 3.0` constant — `hpc/src/run_pipeline.py:165`
- `valid_window_starts(blocks, a, b, index, max_step_h, L, H)` — new `index`
  parameter; a window start is valid only if all `L-1` consecutive steps inside
  the window are ≤ `max_step_h`, via `sliding_window_view` over a gap mask —
  `hpc/src/run_pipeline.py:515-539`
- Callers pass `feats_df.index`: train mode `hpc/src/run_pipeline.py:1047-1050`,
  predict mode `hpc/src/run_pipeline.py:920`
- Runtime verification log ("Window contiguity check") in train mode —
  `hpc/src/run_pipeline.py:1064-1068`
- Result: 0 of 4,054,925 within-window steps exceed 3 h (was 19.2% violating;
  worst window spanned 6.7 years).

### ✅ N3 — Gap-aware, length-capped imputation (High)
- Whole-year synthesis removed. New scheme fills only EMPTY 2-h bins that sit
  between data (interior gaps) with length ≤ `--impute-max-gap` (default 12
  bins = 24 h) — `hpc/src/run_pipeline.py:297-352`
- `_synthetic_row()` now synthesizes ALL feature columns (FEATURE_BASE +
  WHTE/WMSH + directions from station medians) so imputed rows survive feature
  engineering — `hpc/src/run_pipeline.py:241-251`
- `_monthly_ref_stats()`: station 2011–2014 → station all-years → global
  fallback — `hpc/src/run_pipeline.py:228-239`
- Imputed rows carry their mooring's station_key/label (fixes the groupby
  dropna exclusion) — `hpc/src/run_pipeline.py:341-343`
- Flags: `--no-impute` (`hpc/src/run_pipeline.py:992`), `--impute-max-gap` (`:994`)
- Reporting: `n_imputed` + `imputed_fraction` + `moorings_in_data` in
  `results.json["config"]` — `hpc/src/run_pipeline.py:1127-1131`
- Result: 2,254 short-gap rows (was 1,113,600), all of which survive FE.

### ✅ N4 — QC filtering on load (High)
- Rows with `WHTH_quality_control ∈ {2,3,4}` dropped on load, count logged —
  `hpc/src/run_pipeline.py:264-269`
- Escape hatch `--no-qc-filter` — `hpc/src/run_pipeline.py:996`
- Result: 3,203 bad rows dropped on the real dataset.

### ✅ R1/M1 — Tests now exercise the real pipeline (High)
- `hpc/scripts/smoke_test.py` rewritten: calls `load_and_impute` (line 50),
  `engineer_features` (61), real windowing (74-76), contiguity regression
  (83-89), real FPT forward (96-101), artifact roundtrip (109-124).
- `hpc/scripts/extended_test.py` rewritten: real load/engineer (47-48),
  contiguity regression (67-72), atomic-checkpoint roundtrip (116-121), slurm
  validation incl. the S1 regression "NO hf_token in srun" (194).
- `hpc/scripts/Pipeline_libraries_test.py` rewritten as a thin local driver:
  synthetic 3-mooring data → real `load_and_impute` (72) → `engineer_features`
  → contiguity check → `train_fpt` (real trainer) → `train_gbr` (real trainer)
  → predict-flow sanity. Runs locally on CPU — this is the CI gate.

### ✅ R2/R3 — Atomic checkpoints + FPT resume (High)
- `_atomic_save(obj, path)` — temp file + `os.replace`, corruption-proof —
  `hpc/src/run_pipeline.py:137-142`
- Used for `fpt_best.pt` (619), `fpt_epoch.pt` (624), `pllama_best.pt` (825)
- FPT resume from `fpt_epoch.pt` (model/optimizer/scheduler/best_val, epoch+1)
  with from-scratch fallback — `hpc/src/run_pipeline.py:594-606`
- Guarded best-checkpoint load with "using final weights" fallback —
  `hpc/src/run_pipeline.py:631-634`

### ✅ S1 — HF token off the command line (High security)
- `run_job.slurm`: srun invocation no longer passes `--hf_token` (token was
  visible via `ps`/`sacct`); comment explains why — `hpc/scripts/run_job.slurm:85-88`
- Token now flows only through the `HF_TOKEN` env var; `whoami` check only runs
  when the var is set, else a clear "Llama will be SKIPPED" message —
  `hpc/scripts/run_job.slurm:89-102`
- Regression test: `extended_test.py:194` asserts `"--hf_token" not in slurm`.

## 9b. Medium-Severity Fixes Applied (v2.2) — what changed and where

All line numbers refer to the current files (2026-09-01).

### ✅ N5 — Duplicate (TIME, mooring) collisions no longer averaged
Coordinate rounding can collapse distinct deployments into one bin — those
2,739 duplicate rows were silently averaged by `resample().mean()`.
`load_and_impute` now drops duplicates within (TIME, mooring) before
resampling, keeping the best-QC row (stable argsort puts QC=0 first, NaN
last) — `hpc/src/run_pipeline.py:218-229`. (The bin-contamination half was
already resolved in v2.1: gap imputation only fills empty bins.)

### ✅ N6 — Missing direction no longer encoded as north
`_engineer_station_block` adds `WPDI_present` / `WWPD_present` /
`SWPD_present` binary features alongside sin/cos, so the model can
distinguish "missing direction" from "north" —
`hpc/src/run_pipeline.py:342-348`. Feature count is now 34.

### ✅ N7 — README benchmark table relabeled as legacy
The results table is explicitly labeled "legacy benchmark (kept for
reference only)" with a per-model regime column and the reason it is not
reproducible, plus the first v2.1 pooled reference run —
`README.md:171-191`.

### ✅ N8 — Partial anomaly columns dropped from the HPC contract
`anomaly_score/anomaly_flag/anomaly_score_z` (step1 ran on one source file
only — 17,815 NaN) are dropped by the export adapter with a NOTE; they
remain in `merged_wave_data.csv` for future use —
`scripts/export_for_hpc.py:135-142`.

### ✅ R4 — SLURM hardening
`set -euo pipefail` (`run_job.slurm:25`); the in-job `pip install` is
removed (the env comes from `environment.yml`) and replaced with an
import-assert that fails fast on a wrong Python —
`hpc/scripts/run_job.slurm:70-75`.

### ✅ R5 — Seeded, fully-recorded runs
`--seed` flag (default 42) + `torch.manual_seed`/`np.random.seed` in main —
`hpc/src/run_pipeline.py:997,1035-1036`. `results.json["config"]` now
records seed, epochs, batch sizes, split fractions, buffer, train/val date
boundaries and per-mooring split membership —
`hpc/src/run_pipeline.py:1170-1181`.

### ✅ R6 — TimeSeriesSplit for GBR hyperparameter search
`RandomizedSearchCV(cv=TimeSeriesSplit(n_splits=3))` — no more future→past
validation leakage — `hpc/src/run_pipeline.py:105,624-628`.

### ✅ P1 — Pre-tensored sequence datasets
`SeqDataset` converts X/y to tensors once in `__init__` (was a numpy→torch
copy per sample); local test runtime dropped 55 s → 28 s —
`hpc/src/run_pipeline.py:460-470`.

### ✅ P2 — GPU request standardized on single GPU
The pipeline is single-GPU by design (`device_map={"":0}`); docs now agree:
slurm header notes (`run_job.slurm:17-22`), HPC_GUIDE example
(`hpc/HPC_GUIDE.md:110-126`), DEPLOYMENT_CHECKLIST Step 8.

### ✅ P4 — Row-level Python loops removed
Mooring assignment is vectorized (rounded columns + zip + dict lookup, no
`itertuples`) in the shared module — `hpc/src/moorings.py:37-65`. The
remaining per-mooring `groupby` loop in `engineer_features` is inherent to
the design.

### ✅ P5 — env_check reads a sample, not the full CSV
Integrity check reads `nrows=5000` with a comment explaining the login-node
policy; full-data checks live in smoke_test (salloc) —
`hpc/scripts/env_check.py:99-105`.

### ✅ M2 — Shared moorings module (adapter duplication removed)
New `hpc/src/moorings.py` is the single source of truth for
`assign_moorings`/constants; `run_pipeline.py` imports it
(`hpc/src/run_pipeline.py:154-156`) and the adapter's ~30-line copy is
deleted (`scripts/export_for_hpc.py:30-33`). One change now updates both
callers.

### ✅ M3 — Config-file hyperparameters with CLI precedence
`--config file.json` overlays epochs, batch_size, llama_batch_size,
impute_max_gap, seed, split [tr,val,test], buffer; a key applies only if
its CLI value still equals the parser default, unknown keys warn —
`hpc/src/run_pipeline.py:998-1000,1020-1032`. Effective split/buffer logged
(`:1055-1060`) and recorded in results.json (`:1170-1181`).

### ✅ M4 — Portable scratch root in the HPC tests
`SCRATCH` honors `IMOS_SCRATCH` env var with the Bunya default —
`hpc/scripts/smoke_test.py:21`, `hpc/scripts/extended_test.py:18` — the
tests can now run off-cluster/CI.

### ✅ M6 — environment.yml version-pinned
Scientific + HF stack pinned to compatible ranges (transformers >=4.36,<6
matching the v4/v5 loader support; sklearn/pandas/numpy ranges) with a note
to tighten to exact pins after a verified Bunya build —
`hpc/environment.yml:3,10-31`.

### ✅ D1 — Split membership recorded per mooring
`results.json["config"]["split_by_mooring"]` records each mooring block's
train/val/test row counts, making the global-split caveat auditable —
`hpc/src/run_pipeline.py:1106-1113,1180`.

### ✅ D2 — `--predict-from` for rolling forecasts
Predict mode keeps only windows whose forecast time ≥ the given ISO
timestamp, logging kept/total — `hpc/src/run_pipeline.py:1001,908-918`.

### ✅ D4 — GBR evaluated on the same window set as FPT/Llama
`train_gbr(..., te_starts=...)` reports its headline RMSE/R2 on window
target rows (`te_starts + SEQ_LEN`), with the row-wise metrics logged as
secondary — `hpc/src/run_pipeline.py:658-676`. results.json model metrics
are now comparable across models.

### ✅ O1 — CI pipeline
`.github/workflows/ci.yml`: syntax-checks all pipeline code, runs the local
pipeline test (real trainers on synthetic data), and smoke-tests the
merge → export chain. (Runs on push/PR; verify the first GitHub run.)

### ✅ O2 — Apptainer definition
`hpc/apptainer.def` builds the environment from `environment.yml` into a
container with the pipeline as runscript; conda remains the fallback.
Marked "untested on Bunya" until the first build is validated.

### ✅ O3 — Requeue + failure notifications
`#SBATCH --requeue` (safe with atomic checkpoints + resume) and commented
`--mail-type=END,FAIL`/`--mail-user` lines — `hpc/scripts/run_job.slurm:40-44`.

## 9c. Low-Severity Fixes Applied (v2.3) — what changed and where

All line numbers refer to the current files (2026-09-01).

### ✅ N9 — Per-bin sample count exposes the sampling regime
`_engineer_station_block` adds `n_samples_in_bin` (count of WHTH samples in
each 2-h bin) so the model can distinguish 10-min bursts from 1-h/2-h
cadences averaged into the same bin — `hpc/src/run_pipeline.py:352-354`.
Feature count is now **35**.

### ✅ S2 — Account placeholder instead of a committed account
`#SBATCH --account=CHANGE_ME` with a "find yours with groups" comment —
`hpc/scripts/run_job.slurm:39-40`; checklist Step 8 wording updated
(`hpc/DEPLOYMENT_CHECKLIST.md`). (The `YOUR_HF_TOKEN` half was already
removed in S1.)

### ✅ P3 — Vectorized physics correction
`physics_correct` now operates on numpy arrays (mask + `np.where`/`np.minimum`
per constraint, per-element violation counts) while keeping the scalar API
the tests use — `hpc/src/run_pipeline.py:441-469`. All four call sites
(train_fpt, train_gbr, train_llama, run_predict) now call it vectorized —
e.g. `hpc/src/run_pipeline.py:639-645` — removing four ~150k-iteration
Python loops.

### ✅ M5 — Dead imports removed; training history recorded
Removed unused `matplotlib`/`plt`/`sns`/`Path`/`mean_absolute_error` imports
(`hpc/src/run_pipeline.py:28-30,89-97`) and the orphaned FPT `hist` is now
recorded in `results.json["config"]["fpt_history"]` —
`hpc/src/run_pipeline.py:1109-1114,1204`.

### ✅ D5 — Checkpoint metadata prevents confusing shape errors
All checkpoints embed `n_feat` + a 12-char `feature_cols_sha` fingerprint:
`fpt_best.pt` (`:626`), `pllama_best.pt` (`:861-862`), `gbr_model.pkl`
(`:679-682`); `_feature_cols_sha` helper at `:174-175`. `run_predict`
validates metadata on load and exits with a clear "trained on a different
feature set" message before any shape error — `hpc/src/run_pipeline.py:943-958`
(applied to all three model loads at `:980-995`). Legacy-format checkpoints
(no metadata) still load.

### ✅ D6 — Wave-column dtype coercion on load
`load_and_impute` coerces object-dtype `FEATURE_BASE`/`DIR_VARS`/WHTH-family
columns with `pd.to_numeric` and logs the fixed columns — instead of
crashing inside `resample()` with an opaque error —
`hpc/src/run_pipeline.py:218-224`.

### ✅ O4 — rsync deletes stale remote files
`upload_data.sh` adds `--delete` to the `src/` and `scripts/` rsync steps
(and explicitly ships `moorings.py`) — `hpc/scripts/upload_data.sh:56-58,67-69`.
(The PowerShell uploader uses scp per file; a fresh-upload convention is
documented in the checklist.)

### ✅ O5 — Logger uses a single file handle
`Logger` opens the log file once per session (was open/append/close per
line) with per-line flush preserved for live `tail -f` —
`hpc/src/run_pipeline.py:107-131`; added `warn()`/`error()` level helpers
(`:122-125`) and `close()`.

---

## 9. Code & Delivery Audit (v1 findings, retained)

*28 findings — severity, problem, fix, effort — reliability, security, performance,
maintainability, design, DevOps. Full detail in git history of this file (v1).*

### Reliability
| # | Sev | Problem | Fix | Effort |
|---|---|---|---|---|
| R1 | High | smoke/extended tests inline stale single-station FE logic; never call the real functions — false confidence. | ✅ FIXED v2.1 — both rewritten around `load_and_impute`/`engineer_features`/`valid_window_starts` (§8b). | 1 week |
| R2 | High | Non-atomic checkpoint writes; unguarded `torch.load` can kill the job. | ✅ FIXED v2.1 — `_atomic_save` (tmp+`os.replace()`); guarded loads with from-scratch fallback (§8b). | 1–2 d |
| R3 | High | FPT has no resume; 4-day walltime, no `--requeue`. | ✅ FIXED v2.1 — resume from `fpt_epoch.pt` like Llama (§8b). | 1–2 d |
| R4 | Med | slurm lacks `set -euo pipefail`; in-job `pip install` drifts versions; failures masked by `tail -1`. | `set -euo pipefail`; delete pip step; assert torch import. | ✅ FIXED v2.2 — `set -euo pipefail`, pip step removed, import-assert (§9b). **v2.4 amendment:** the final job reinstates a pinned, idempotent pip install of the 4 small reporting extras only (pyyaml/psutil/networkx/Pillow); the scientific stack always comes from `environment.yml`. | Quick |
| R5 | Med | Torch not seeded; results.json lacks seeds/epochs/batch/date-ranges. | Seed; extend `config`. | ✅ FIXED v2.2 — seeds + full config capture incl. dates (§9b). | Quick |
| R6 | Med | GBR CV uses default KFold on time-ordered data (future→past leakage). | `TimeSeriesSplit`. | ✅ FIXED v2.2 — `TimeSeriesSplit` (§9b). | Quick |

### Security
| # | Sev | Problem | Fix | Effort |
|---|---|---|---|---|
| S1 | High | HF token expanded on srun command line (visible via `ps`/`sacct`). | ✅ FIXED v2.1 — dropped from srun; env var only + slurm regression test (§8b). | Quick |
| S2 | Low | Committed `a_rahimi` account + `YOUR_HF_TOKEN` placeholder. | ✅ FIXED v2.3 — `--account=CHANGE_ME` (token half fixed in S1). | Quick |

### Performance & resource waste
| # | Sev | Problem | Fix | Effort |
|---|---|---|---|---|
| P1 | Med | Per-sample numpy→torch copy, `num_workers=0`. | Pre-tensor datasets or `num_workers=2–4`. | ✅ FIXED v2.2 — pre-tensored `SeqDataset` (§9b). | Quick |
| P2 | Med | `--gres=gpu:h100:1` vs docs' `h100:3` — pipeline is single-GPU. | Standardize on 1 GPU (or implement DDP). | ✅ FIXED v2.2 — standardized on 1 GPU across slurm/docs (§9b). | Quick |
| P3 | Low | Python-loop physics correction over ~150k rows. | ✅ FIXED v2.3 — vectorized `physics_correct` (§9c). | Quick |
| P4 | Low | `itertuples` row loops for station keys; per-block groupby overhead. | Vectorize with `np.round` + zip. | ✅ FIXED v2.2 — vectorized mooring assignment (no row loops) (§9b). | 1–2 d |
| P5 | Low | env_check reads 65 MB CSV twice; tests run on login node. | `nrows=5` check; salloc for tests. | ✅ FIXED v2.2 — env_check samples nrows=5000 (§9b). | Quick |

### Maintainability
| # | Sev | Problem | Fix | Effort |
|---|---|---|---|---|
| M1 | High | FE math duplicated in 4 places (pipeline + 3 test scripts), already drifted. | ✅ FIXED v2.1 — all three test scripts now call the real functions (with R1). | 1 week |
| M2 | Med | `export_for_hpc.py` copy-pastes station-key logic. | Shared `station_keys.py` module. | ✅ FIXED v2.2 — shared `hpc/src/moorings.py` (§9b). | 1–2 d |
| M3 | Med | All hyperparameters are code constants; results can't be traced to config. | Config file + dump into results.json. | ✅ FIXED v2.2 — `--config` overlay + effective config in results.json (§9b). | 1 week |
| M4 | Med | Tests hardcode `/scratch/user/$USER` — can't run in CI. | Env-var scratch root. | ✅ FIXED v2.2 — `IMOS_SCRATCH` env override (§9b). | 1–2 d |
| M5 | Low | Unused imports (`sns`, `plt`, `Path`, `mean_absolute_error`); orphaned `hist`. | ✅ FIXED v2.3 — imports removed; `hist` recorded in results.json (§9c). | Quick |
| M6 | Low | environment.yml unpinned (floats per build). | Pin after a verified build. | ✅ FIXED v2.2 — version ranges pinned (§9b). | Quick |

### Design & scalability
| # | Sev | Problem | Fix | Effort |
|---|---|---|---|---|
| D1 | Med | 80/10/10 applies to station-rows, not the time axis; split membership not recorded. | Record per-station split counts; consider time-axis split once N1/N2 land. | ✅ FIXED v2.2 — `split_by_mooring` recorded in config (§9b). | Quick |
| D2 | Med | Predict recomputes features for the whole CSV each run; no incremental mode. | `--predict_from` or feature cache. | ✅ FIXED v2.2 — `--predict-from` window slicing (§9b). | 1 week |
| D3 | Med | Imputation has no opt-out or reporting (now superseded by N3). | See N3. | — |
| D4 | Med | GBR (rows) vs FPT/Llama (windows) metric bases incomparable in results.json. | Evaluate GBR on the same window set. | ✅ FIXED v2.2 — GBR evaluated on window set, row-wise secondary (§9b). | 1–2 d |
| D5 | Low | Mixed-version checkpoint dirs fail with confusing shape errors. | ✅ FIXED v2.3 — n_feat + feature_cols sha embedded and validated on load (§9c). | Quick |
| D6 | Low | No dtype coercion for wave columns (object dtypes crash resample). | ✅ FIXED v2.3 — coercion on load with log (§9c). | Quick |

### DevOps
| # | Sev | Problem | Fix | Effort |
|---|---|---|---|---|
| O1 | Med | No CI; nothing runs the pipeline automatically. | GitHub Actions: synthetic 3-station GBR train+predict + assertions. | ✅ FIXED v2.2 — `.github/workflows/ci.yml` (§9b). | 1–2 d |
| O2 | Med | No containerization (Bunya supports Apptainer). | Apptainer definition file; conda fallback. | ✅ FIXED v2.2 — `hpc/apptainer.def` (§9b). | 1 week |
| O3 | Med | Silent job failures; no requeue. | `--mail-type=END,FAIL` + `--requeue` (after R2/R3). | ✅ FIXED v2.2 — `--requeue` + mail directives (§9b). | Quick |
| O4 | Low | rsync without `--delete` leaves stale remote files. | ✅ FIXED v2.3 — `--delete` on src/ + scripts/ rsyncs (§9c). | Quick |
| O5 | Low | Logger opens file per line; no levels. | ✅ FIXED v2.3 — single file handle + warn/error helpers (§9c). | Quick |

---

## 10. Prioritized Roadmap (v2.2)

**Phase 0 — Data reality: DONE ✅ (v2.1)** — N1, N2, N3, N4 fixed.

**Phase 1 — Safety & correctness: DONE ✅ (v2.1/v2.2)** — S1, R2/R3, R1/M1
fixed; R4, R5, R6, P2 fixed in v2.2.

**Phase 2 — Data follow-ups: DONE ✅ (v2.2)** — N5 (dup dedup), N6 (direction
presence flags), N7 (benchmark relabel), N8 (anomaly columns dropped from
contract) fixed.

**Phase 3 — Tests, CI & tooling: DONE ✅ (v2.2)** — O1 CI workflow, M4 portable
scratch, M6 pinned environment.yml, P5 lightweight env_check, O3 requeue/mail,
O2 Apptainer definition (untested on Bunya — validate first build).

**Phase 4 — Design hardening: MOSTLY DONE ✅ (v2.2)** — M2 shared moorings
module, M3 config overlay, D1 split membership, D2 `--predict-from`, D4
comparable GBR metrics, P1 pre-tensored datasets, P4 vectorized mooring
assignment. Remaining: D5 (checkpoint metadata), D6 (dtype coercion guards).

**Phase 5 — Low fixes: DONE ✅ (v2.3)**
- ~~D5~~ checkpoint metadata, ~~D6~~ dtype coercion, ~~N9~~ n_samples_in_bin,
  ~~P3~~ vectorized physics, ~~M5~~ dead imports + hist capture,
  ~~O4~~ rsync `--delete`, ~~O5~~ single-handle logger, ~~S2~~ account
  placeholder — all fixed, details in §9c.

**Remaining operational validations (not code issues):**
- Validate the first Bunya Apptainer build (O2) and the first GitHub CI run (O1)
- Re-run the HPC GPU benchmark suite (Llama included) on the v2.3 feature set
- Consider a per-mooring split variant if the research questions demand it

**Top risks after v2.2:** (1) unchanged from v2.1 — gaps longer than 24 h are
not trained on; whether the 4-day dense-deployment windows generalize to
operational forecasting is a research question. (2) Old checkpoints and
`feature_cols.json` are incompatible with v2.2 (34 features now) — retrain.
(3) The GBR headline metric basis changed in v2.2 (window-based) — compare
against the v2.1 row-wise number only via the secondary log line.

---

## Appendix — Reproduction

```bash
# venv with numpy/pandas/scikit-learn/torch (requirements.txt)
.venv/Scripts/python - <<'EOF'
import sys; sys.path.insert(0, "hpc/src")
from run_pipeline import load_and_impute, engineer_features, valid_window_starts, Logger, BUFFER
import numpy as np
LOG = Logger()
df = load_and_impute("datasets/cleaned_data_merged.csv", LOG)          # 1,270,279 rows
feats, cols, ref, blocks = engineer_features(df, LOG)                  # 4,698 rows, 25 blocks
N = len(feats); s80, s90 = int(.8*N), int(.9*N)
tr = valid_window_starts(blocks, 0, s80)
va = valid_window_starts(blocks, s80+BUFFER, s90)
te = valid_window_starts(blocks, s90+BUFFER, N)
print(len(tr), len(va), len(te))                                       # 3350 261 273
g = feats.index.to_series().diff().dt.total_seconds()/3600
print((g > 3).mean().round(3))                                         # 0.192 within-window steps > 3 h
EOF
```
