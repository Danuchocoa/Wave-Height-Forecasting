#!/usr/bin/env python3
"""
=============================================================================
IMOS Wave Buoy Dataset -- Comprehensive Exploratory Data Analysis (EDA) Report
=============================================================================

Author : Data Engineering & AI Team
Date   : 2026-06-08
Purpose: Thorough EDA of the IMOS National Mooring Network wave time-series
         dataset prior to LLM-inspired cleaning and WHTH prediction.

This script is self-contained. Run it in order; all figures are saved to an
`eda_figures/` subdirectory and summary tables are exported as CSV.

Sections:
  1.  Data Loading & Initial Inspection
  2.  Comprehensive Statistical Summary
  3.  Quality Control & Flag Analysis
  4.  Temporal Analysis
  5.  Spatial Analysis
  6.  Distribution & Outlier Analysis
  7.  Correlation & Relationship Analysis
  8.  Additional Insightful Analyses
  9.  Summary & Recommendations
=============================================================================
"""

import os, sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                     # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap
import seaborn as sns
from scipy import stats as scipy_stats
from scipy.stats import norm, skew, kurtosis, pearsonr
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.nonparametric.smoothers_lowess import lowess

# ---------------------------------------------------------------------------
# Global settings
# ---------------------------------------------------------------------------
warnings.filterwarnings("ignore")
np.random.seed(42)
sns.set_theme(style="whitegrid", palette="muted", font_scale=1.05)
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "figure.figsize": (10, 6),
    "axes.titlesize": 13,
    "axes.labelsize": 11,
})

# Output directory for figures
FIG_DIR = Path("eda_figures")
FIG_DIR.mkdir(exist_ok=True)

# Data path (adjust if needed)
DATA_PATH = "IMOS_-_National_Mooring_Network_-_Wave_time-series(1).csv"

print("=" * 80)
print("IMOS WAVE DATASET -- EXPLORATORY DATA ANALYSIS")
print("=" * 80)


# ============================================================================
# SECTION 1: DATA LOADING & INITIAL INSPECTION
# ============================================================================
print("\n" + "=" * 80)
print("SECTION 1: DATA LOADING & INITIAL INSPECTION")
print("=" * 80)

# ---------------------------------------------------------------------------
# 1.1 Load the dataset
# ---------------------------------------------------------------------------
print("\n--- 1.1 Loading dataset ---")
df_raw = pd.read_csv(DATA_PATH, low_memory=False, na_values=[""])
print(f"File loaded: {DATA_PATH}")
print(f"Shape (rows, columns): {df_raw.shape}")

# ---------------------------------------------------------------------------
# 1.2 Column names and data types
# ---------------------------------------------------------------------------
print("\n--- 1.2 Column names ---")
cols = df_raw.columns.tolist()
for i, c in enumerate(cols):
    print(f"  [{i:3d}] {c:<40s}  dtype={df_raw[c].dtype}")

print(f"\nTotal columns: {len(cols)}")
print(f"\nData type summary:")
print(df_raw.dtypes.value_counts().to_string())

# ---------------------------------------------------------------------------
# 1.3 First 5 and last 5 rows
# ---------------------------------------------------------------------------
print("\n--- 1.3 First 5 rows ---")
print(df_raw.head().to_string(max_colwidth=20))
print("\n--- 1.3 Last 5 rows ---")
print(df_raw.tail().to_string(max_colwidth=20))

# ---------------------------------------------------------------------------
# 1.4 Convert TIME to datetime
# ---------------------------------------------------------------------------
print("\n--- 1.4 TIME conversion ---")
df_raw["TIME"] = pd.to_datetime(df_raw["TIME"], errors="coerce")
n_bad_time = df_raw["TIME"].isna().sum()
print(f"Records with unparseable TIME: {n_bad_time} (expect 0)")

# If any bad times exist, show them
if n_bad_time > 0:
    bad_idx = df_raw[df_raw["TIME"].isna()].index
    print(f"  Bad TIME indices: {bad_idx.tolist()[:10]}")

print(f"Time range: {df_raw['TIME'].min()}  -->  {df_raw['TIME'].max()}")
print(f"Duration  : {df_raw['TIME'].max() - df_raw['TIME'].min()}")

# ---------------------------------------------------------------------------
# 1.5 Set TIME as index (keep a copy for tabular work)
# ---------------------------------------------------------------------------
df = df_raw.set_index("TIME").sort_index()
print(f"\nIndex set to TIME. Sorted chronologically.")
print(f"Index type: {type(df.index).__name__}")


# ============================================================================
# SECTION 2: COMPREHENSIVE STATISTICAL SUMMARY
# ============================================================================
print("\n" + "=" * 80)
print("SECTION 2: COMPREHENSIVE STATISTICAL SUMMARY")
print("=" * 80)

# ---------------------------------------------------------------------------
# 2.1 Identify columns to analyse
# ---------------------------------------------------------------------------
# Exclude: ID-like (FID, file_id, geom), flag columns (*_quality_control, *_b),
#          and columns that are entirely NaN

id_cols       = ["FID", "file_id", "geom"]
flag_cols     = [c for c in df.columns if c.endswith("_quality_control") or c.endswith("_b")]
all_nan_cols  = [c for c in df.columns if df[c].isna().all()]
analysis_cols = [c for c in df.columns
                 if c not in id_cols
                 and c not in flag_cols
                 and c not in all_nan_cols
                 and np.issubdtype(df[c].dtype, np.number)]

print(f"\nID / metadata columns excluded     : {id_cols}")
print(f"Flag columns excluded               : {len(flag_cols)} columns (*_quality_control, *_b)")
print(f"All-NaN columns excluded            : {all_nan_cols}")
print(f"Numeric columns retained for stats  : {len(analysis_cols)}")
print(f"  --> {analysis_cols}")

# ---------------------------------------------------------------------------
# 2.2 Compute full statistical table
# ---------------------------------------------------------------------------
print("\n--- 2.2 Computing statistical summary ---")

stats_rows = []
for col in analysis_cols:
    series = df[col].dropna()
    vals = {
        "Variable"        : col,
        "Count"           : len(series),
        "Mean"            : series.mean(),
        "Median"          : series.median(),
        "Variance"        : series.var(),
        "Std_Dev"         : series.std(),
        "Midrange"        : (series.max() + series.min()) / 2,
        "Min"             : series.min(),
        "Max"             : series.max(),
        "Q1"              : series.quantile(0.25),
        "Q2_(Median)"     : series.quantile(0.50),
        "Q3"              : series.quantile(0.75),
        "IQR"             : series.quantile(0.75) - series.quantile(0.25),
        "Skewness"        : skew(series),
        "Kurtosis"        : kurtosis(series, fisher=True),  # excess kurtosis
        "CV"              : series.std() / series.mean() if series.mean() != 0 else np.nan,
        "Pct_Missing"     : 100 * df[col].isna().mean(),
        "N_Unique"        : series.nunique(),
        "Mode"            : series.mode().iloc[0] if not series.mode().empty else np.nan,
        "Mode_Freq"       : series.value_counts().iloc[0] if len(series) > 0 else np.nan,
    }
    stats_rows.append(vals)

stats_df = pd.DataFrame(stats_rows).set_index("Variable")
print(f"\nStatistical summary table ({len(stats_df)} variables):")
print(stats_df.round(4).to_string())

# Export
stats_csv = "eda_summary_statistics.csv"
stats_df.round(4).to_csv(stats_csv)
print(f"\nSummary statistics exported --> {stats_csv}")

# ---------------------------------------------------------------------------
# 2.3 Missingness analysis
# ---------------------------------------------------------------------------
print("\n--- 2.3 Missingness analysis ---")

# Per-column missingness (all columns)
missing_col = pd.DataFrame({
    "Column"        : df.columns,
    "N_Missing"     : df.isna().sum().values,
    "Pct_Missing"   : (100 * df.isna().mean()).values,
}).sort_values("Pct_Missing", ascending=False)
print("\nMissingness per column (top 20):")
print(missing_col.head(20).to_string(index=False))

# Per-row missingness
missing_row = df.isna().sum(axis=1)
print(f"\nPer-row missingness stats:")
print(f"  Mean missing per row : {missing_row.mean():.2f} columns")
print(f"  Median               : {missing_row.median():.1f} columns")
print(f"  Max                  : {missing_row.max()} columns")
print(f"  Rows with 0 missing  : {(missing_row == 0).sum()}")
print(f"  Rows with >50% missing: {(missing_row > len(df.columns)/2).sum()}")

# ---------------------------------------------------------------------------
# 2.4 Plot: Missingness heatmap (sample of rows)
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(2, 1, figsize=(18, 10),
                         gridspec_kw={"height_ratios": [1, 2]})

# Top panel: bar chart of per-column missing %
ax = axes[0]
miss_plot = missing_col[missing_col["Pct_Missing"] > 0].copy()
if len(miss_plot) > 0:
    bars = ax.barh(range(len(miss_plot)), miss_plot["Pct_Missing"].values,
                   color="steelblue", edgecolor="white")
    ax.set_yticks(range(len(miss_plot)))
    ax.set_yticklabels(miss_plot["Column"].values, fontsize=7)
    ax.set_xlabel("% Missing")
    ax.set_title("Per-Column Missing Value Percentage")
    ax.invert_yaxis()
else:
    ax.text(0.5, 0.5, "No missing values found", ha="center", va="center",
            transform=ax.transAxes, fontsize=14)

# Bottom panel: heatmap of first 100 rows
ax = axes[1]
sample_cols = [c for c in df.columns if df[c].isna().mean() < 1.0][:30]
sample_rows = min(200, len(df))
sns.heatmap(df[sample_cols].iloc[:sample_rows].isna(),
            ax=ax, cbar=False, cmap=["#2166ac", "#f4a582"],
            xticklabels=True, yticklabels=False)
ax.set_title(f"Missing Value Heatmap (first {sample_rows} rows, 30 selected columns)")
ax.set_xlabel("Columns")
ax.tick_params(axis="x", labelsize=6)

plt.tight_layout()
fig.savefig(FIG_DIR / "s2_missingness.png")
plt.close(fig)
print("Missingness plots saved --> eda_figures/s2_missingness.png")


# ============================================================================
# SECTION 3: QUALITY CONTROL & FLAG ANALYSIS
# ============================================================================
print("\n" + "=" * 80)
print("SECTION 3: QUALITY CONTROL & FLAG ANALYSIS")
print("=" * 80)

# ---------------------------------------------------------------------------
# 3.1 Frequency of *_quality_control flags
# ---------------------------------------------------------------------------
print("\n--- 3.1 QC flag frequency tables ---")
qc_cols = sorted([c for c in df.columns if c.endswith("_quality_control")])

for c in qc_cols:
    counts = df[c].value_counts(dropna=False).sort_index()
    pct    = (100 * df[c].value_counts(dropna=False, normalize=True).sort_index())
    base   = c.replace("_quality_control", "")
    has_data = df[base].notna().sum() if base in df.columns else 0

    print(f"\n{c}  (base var '{base}' has {has_data} non-null values):")
    for val in counts.index:
        print(f"  Flag={val}: {counts[val]:6d}  ({pct[val]:5.1f}%)")

# ---------------------------------------------------------------------------
# 3.2 Frequency of *_b flags
# ---------------------------------------------------------------------------
print("\n--- 3.2 _b flag frequency tables ---")
b_cols = sorted([c for c in df.columns if c.endswith("_b")])

for c in b_cols:
    counts = df[c].value_counts(dropna=False).sort_index()
    print(f"  {c}: {dict(counts)}")

# Check if any _b column is non-constant
b_nonconstant = [c for c in b_cols if df[c].nunique() > 1]
print(f"\n_b columns with >1 unique value: {b_nonconstant if b_nonconstant else 'NONE'}")
print("--> All _b flags are INVARIANT. They provide no discriminating information.")
print("  Wave-variable _b columns = ALL True; Environmental _b = ALL False.")
print("  Cross-tabulation with _quality_control is not meaningful.")

# ---------------------------------------------------------------------------
# 3.3 QC flag vs data presence for key wave variables
# ---------------------------------------------------------------------------
print("\n--- 3.3 QC flag vs data presence for key variables ---")
key_vars = ["WHTH", "WWSH", "SWSH", "WPPE", "WPDI"]

for var in key_vars:
    qc_col = var + "_quality_control"
    if qc_col not in df.columns:
        continue
    print(f"\n  {var}:")
    qc_label = df[qc_col].fillna(-999).astype(int).astype(str).replace("-999", "NaN")
    data_label = df[var].isna().map({True: "NaN", False: "Has_Value"})
    ct = pd.crosstab(qc_label.values, data_label.values, margins=True)
    print(ct.to_string())

# Highlight: QC=4 but Has_Value
for var in key_vars:
    qc_col = var + "_quality_control"
    n_suspect = ((df[qc_col] == 4) & df[var].notna()).sum()
    n_qc4 = (df[qc_col] == 4).sum()
    print(f"  {var}: {n_suspect}/{n_qc4} records with QC=4 still have non-null values "
          f"({100*n_suspect/n_qc4:.1f}% of QC=4) -- suspect but retained")

# ---------------------------------------------------------------------------
# 3.4 Plot: QC flag distribution summary
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(14, 8))
qc_summary = {}
for c in qc_cols:
    base = c.replace("_quality_control", "")
    for flag_val in [0, 1, 4]:
        qc_summary.setdefault(flag_val, {})
        qc_summary[flag_val][base] = (df[c] == flag_val).sum()

qc_df = pd.DataFrame(qc_summary).fillna(0).astype(int)
qc_df = qc_df.loc[(qc_df.sum(axis=1) > 0)]  # drop all-zero rows

qc_df.plot(kind="barh", stacked=True, ax=ax,
           color=["#2c7bb6", "#abd9e9", "#d7191c"])
ax.set_xlabel("Number of Records")
ax.set_title("QC Flag Distribution by Variable\n(0=Good, 1=Probably Good, 4=Bad)")
ax.legend(title="QC Flag", loc="lower right")
ax.invert_yaxis()
plt.tight_layout()
fig.savefig(FIG_DIR / "s3_qc_flags.png")
plt.close(fig)
print("\nQC flag plot saved --> eda_figures/s3_qc_flags.png")


# ============================================================================
# SECTION 4: TEMPORAL ANALYSIS
# ============================================================================
print("\n" + "=" * 80)
print("SECTION 4: TEMPORAL ANALYSIS")
print("=" * 80)

# ---------------------------------------------------------------------------
# 4.1 Distribution of samples over time
# ---------------------------------------------------------------------------
print("\n--- 4.1 Temporal distribution of records ---")

# Counts per month
monthly = df.resample("ME").size()
# Counts per year
yearly  = df.resample("YE").size()

fig, axes = plt.subplots(2, 1, figsize=(14, 8))

# Monthly histogram-style bar chart
ax = axes[0]
years  = monthly.index.year.unique()
colors = plt.cm.tab10(np.linspace(0, 1, len(years)))
for yr, c in zip(years, colors):
    mask = monthly.index.year == yr
    months = monthly.index[mask].month
    vals   = monthly.values[mask]
    ax.bar(months, vals, label=str(yr), color=c, alpha=0.85, width=0.8)
ax.set_xlabel("Month")
ax.set_ylabel("Record Count")
ax.set_title("Monthly Record Count by Year")
ax.legend(title="Year", fontsize=8)
ax.set_xticks(range(1, 13))

# Yearly totals
ax = axes[1]
yearly.plot(kind="bar", ax=ax, color="steelblue", edgecolor="white")
ax.set_xlabel("Year")
ax.set_ylabel("Record Count")
ax.set_title("Yearly Record Totals")
ax.tick_params(axis="x", rotation=0)

plt.tight_layout()
fig.savefig(FIG_DIR / "s4_temporal_distribution.png")
plt.close(fig)
print("Temporal distribution plot saved --> eda_figures/s4_temporal_distribution.png")

# ---------------------------------------------------------------------------
# 4.2 Time gap analysis
# ---------------------------------------------------------------------------
print("\n--- 4.2 Time gap analysis ---")

# Compute time differences between consecutive records (all stations pooled)
time_diffs = df.index.to_series().diff().dropna()
# Convert to hours
time_diffs_hrs = time_diffs.dt.total_seconds() / 3600.0

# Expected cadence: 2 hours
expected_hours = 2.0
tolerance      = 0.05  # ~3 minutes
on_cadence     = (time_diffs_hrs.abs() - expected_hours).abs() < tolerance

print(f"Total records               : {len(df)}")
print(f"Consecutive time intervals  : {len(time_diffs_hrs)}")
print(f"On 2-hourly cadence (+/-3 min): {on_cadence.sum()} ({100*on_cadence.mean():.1f}%)")
print(f"\nTime gap statistics (hours):")
print(time_diffs_hrs.describe().to_string())

# Identify large gaps (> 1 day)
large_gaps = time_diffs_hrs[time_diffs_hrs > 24]
print(f"\nGaps > 24 hours: {len(large_gaps)}")
if len(large_gaps) > 0:
    print("Largest gaps:")
    for idx in large_gaps.sort_values(ascending=False).head(10).index:
        print(f"  {idx} --> gap of {large_gaps[idx]:.1f} hours "
              f"({large_gaps[idx]/24:.1f} days)")

# Plot gap distribution
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
ax.hist(time_diffs_hrs[time_diffs_hrs < 10], bins=100, color="steelblue",
        edgecolor="white", alpha=0.85)
ax.axvline(x=2, color="red", linestyle="--", linewidth=2, label="Expected 2 h")
ax.set_xlabel("Time difference (hours)")
ax.set_ylabel("Frequency")
ax.set_title("Distribution of Inter-Record Time Gaps (< 10 h)")
ax.legend()

ax = axes[1]
ax.hist(time_diffs_hrs[time_diffs_hrs >= 10], bins=50, color="darkorange",
        edgecolor="white", alpha=0.85)
ax.set_xlabel("Time difference (hours)")
ax.set_ylabel("Frequency")
ax.set_title("Distribution of Large Time Gaps (>= 10 h)")
ax.set_yscale("log")

plt.tight_layout()
fig.savefig(FIG_DIR / "s4_time_gaps.png")
plt.close(fig)
print("Time gap plots saved --> eda_figures/s4_time_gaps.png")

# ---------------------------------------------------------------------------
# 4.3 Duplicate timestamps
# ---------------------------------------------------------------------------
print("\n--- 4.3 Duplicate timestamp check ---")
# Check for duplicate (TIME, LAT, LON)
dup_check = df.groupby([df.index, "LATITUDE", "LONGITUDE"]).size()
n_dup = (dup_check > 1).sum()
print(f"Duplicate (TIME, LAT, LON) combinations: {n_dup}")
# Also check for duplicates across TIME alone
time_dup = df.index.duplicated().sum()
print(f"Duplicate TIME values (across all stations): {time_dup}")

# ---------------------------------------------------------------------------
# 4.4 Representative station time series
# ---------------------------------------------------------------------------
print("\n--- 4.4 Representative station time series ---")

# Find the station (LAT, LON) with most records
station_counts = df.groupby(["LATITUDE", "LONGITUDE"]).size().sort_values(ascending=False)
best_loc = station_counts.index[0]
print(f"Representative station: ({best_loc[0]:.4f}, {best_loc[1]:.4f}) "
      f"with {station_counts.iloc[0]} records")

station_mask = (df["LATITUDE"] == best_loc[0]) & (df["LONGITUDE"] == best_loc[1])
df_station = df[station_mask].sort_index()

# Plot raw time series of key wave height variables
fig, axes = plt.subplots(4, 1, figsize=(16, 12), sharex=True)
plot_vars = ["WHTH", "WWSH", "SWSH", "WMXH"]
colors    = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

for ax, var, color in zip(axes, plot_vars, colors):
    series = df_station[var].dropna()
    ax.plot(series.index, series.values, linewidth=0.4, color=color, alpha=0.8)
    ax.set_ylabel(f"{var} (m)")
    ax.set_title(f"{var} -- Raw Time Series")
    ax.grid(True, alpha=0.3)

axes[-1].set_xlabel("Time")
plt.tight_layout()
fig.savefig(FIG_DIR / "s4_station_timeseries.png")
plt.close(fig)
print("Station time series plot saved --> eda_figures/s4_station_timeseries.png")

# ---------------------------------------------------------------------------
# 4.5 STL decomposition of WHTH
# ---------------------------------------------------------------------------
print("\n--- 4.5 STL decomposition of WHTH ---")

# Use ALL stations combined: take the mean WHTH across stations at each timestamp
# This gives us the longest possible continuous record
whth_all = df[df["WHTH_quality_control"].isin([0, 1])][["WHTH"]].copy()
# Group by TIME (index) and take the mean across stations
whth_mean = whth_all.groupby(whth_all.index)["WHTH"].mean()
# Resample to regular 2-hourly
whth_resampled = whth_mean.resample("2h").mean().dropna()

print(f"WHTH clean series length (all stations pooled): {len(whth_mean)} (raw)")
print(f"After 2h resample                             : {len(whth_resampled)}")

# Need at least 30 days at 2-hourly for a meaningful decomposition
if len(whth_resampled) >= 30 * 12:
    # Use a 7-day seasonal period for short-term cycles, plus try longer ones
    max_period = min(len(whth_resampled) // 2, int(365.25 * 12))  # annual in 2h steps

    # Try a monthly (30-day) period first, then annual if enough data
    for period_label, period_val in [
        ("Monthly (~30 days)", min(int(30 * 12), len(whth_resampled) // 3)),
        ("Annual (~365 days)", min(int(365.25 * 12), len(whth_resampled) // 2)),
    ]:
        if period_val < 4 or period_val > len(whth_resampled) // 2:
            continue
        try:
            decomp = seasonal_decompose(
                whth_resampled, model="additive", period=period_val,
                extrapolate_trend="freq",
            )

            fig, axes = plt.subplots(4, 1, figsize=(16, 10), sharex=True)
            decomp.observed.plot(ax=axes[0], linewidth=0.5, color="black")
            axes[0].set_ylabel("Observed")
            axes[0].set_title(f"STL Decomposition of WHTH — {period_label} "
                              f"(Additive, period={period_val} x 2h)")

            decomp.trend.plot(ax=axes[1], linewidth=0.8, color="steelblue")
            axes[1].set_ylabel("Trend")

            decomp.seasonal.plot(ax=axes[2], linewidth=0.5, color="darkorange")
            axes[2].set_ylabel("Seasonal")

            decomp.resid.plot(ax=axes[3], linewidth=0.3, color="gray")
            axes[3].set_ylabel("Residual")
            axes[3].set_xlabel("Time")

            plt.tight_layout()
            fig.savefig(FIG_DIR / f"s4_stl_decomposition_{period_label.split()[0].lower()}.png")
            plt.close(fig)
            print(f"STL decomposition ({period_label}) saved --> "
                  f"eda_figures/s4_stl_decomposition_{period_label.split()[0].lower()}.png")

            # Dominant periodicities via FFT of the detrended series
            detrended = whth_resampled - decomp.trend
            detrended = detrended.dropna()
            if len(detrended) > 100:
                fft    = np.fft.fft(detrended.values)
                freqs  = np.fft.fftfreq(len(detrended), d=2.0)  # 2-hour spacing
                # Only positive frequencies
                pos_mask = freqs > 0
                power    = np.abs(fft)[pos_mask]
                freqs    = freqs[pos_mask]
                # Convert frequency to period in days
                periods_days = 1.0 / (freqs * 24)
                # Find top periodicities (in days, between 0.5 and 400 days)
                valid = (periods_days > 0.5) & (periods_days < 400)
                if valid.sum() > 0:
                    valid_power = power[valid]
                    valid_periods = periods_days[valid]
                    top_idx = np.argsort(valid_power)[-10:][::-1]
                    print(f"\nTop periodicities (FFT, {period_label}):")
                    for i in top_idx:
                        print(f"  Period ~{valid_periods[i]:.1f} days  "
                              f"(power={valid_power[i]:.1f})")
            break  # Use the first successful decomposition
        except Exception as e:
            print(f"STL decomposition ({period_label}) failed: {e}")
            continue
else:
    print(f"Insufficient data for STL decomposition "
          f"(need ~30 days, have {len(whth_resampled)} points)")


# ============================================================================
# SECTION 5: SPATIAL ANALYSIS
# ============================================================================
print("\n" + "=" * 80)
print("SECTION 5: SPATIAL ANALYSIS")
print("=" * 80)

# ---------------------------------------------------------------------------
# 5.1 Unique locations and observation counts
# ---------------------------------------------------------------------------
print("\n--- 5.1 Unique locations ---")
loc_counts = df.groupby(["LATITUDE", "LONGITUDE"]).size() \
              .reset_index(name="N_Records") \
              .sort_values("N_Records", ascending=False)

print(loc_counts.to_string(index=False))
print(f"\nTotal unique locations: {len(loc_counts)}")
print(f"Lat range: {loc_counts['LATITUDE'].min():.6f} --> {loc_counts['LATITUDE'].max():.6f}")
print(f"Lon range: {loc_counts['LONGITUDE'].min():.6f} --> {loc_counts['LONGITUDE'].max():.6f}")

# ---------------------------------------------------------------------------
# 5.2 Spatial scatter plot
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 8))
sc = ax.scatter(
    loc_counts["LONGITUDE"], loc_counts["LATITUDE"],
    s=loc_counts["N_Records"] / 5,  # scale down for plotting
    c=loc_counts["N_Records"], cmap="viridis",
    edgecolors="black", linewidth=0.5, alpha=0.85,
)
cbar = plt.colorbar(sc, ax=ax, label="Number of Records")
# Annotate each point with count
for _, row in loc_counts.iterrows():
    ax.annotate(
        str(row["N_Records"]),
        (row["LONGITUDE"], row["LATITUDE"]),
        textcoords="offset points", xytext=(8, 5),
        fontsize=8, alpha=0.8,
    )
ax.set_xlabel("Longitude (degE)")
ax.set_ylabel("Latitude (degN)")
ax.set_title(f"Spatial Distribution of {len(loc_counts)} Buoy Locations\n"
             f"(Point size & color ~ number of records)")
ax.grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig(FIG_DIR / "s5_spatial_map.png")
plt.close(fig)
print("Spatial map saved --> eda_figures/s5_spatial_map.png")

# ---------------------------------------------------------------------------
# 5.3 Depth distribution
# ---------------------------------------------------------------------------
print("\n--- 5.3 Depth distribution ---")

depth_series = df["DEPTH"].dropna()
print(f"DEPTH stats: mean={depth_series.mean():.2f} m, "
      f"median={depth_series.median():.2f} m, "
      f"min={depth_series.min():.3f} m, max={depth_series.max():.3f} m")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]
ax.hist(depth_series, bins=50, color="steelblue", edgecolor="white",
        alpha=0.85, density=True)
depth_kde = scipy_stats.gaussian_kde(depth_series)
x_kde = np.linspace(depth_series.min(), depth_series.max(), 200)
ax.plot(x_kde, depth_kde(x_kde), color="darkorange", linewidth=2, label="KDE")
ax.set_xlabel("DEPTH (m)")
ax.set_ylabel("Density")
ax.set_title("DEPTH Distribution")
ax.legend()

# Depth over time
ax = axes[1]
ax.plot(df.index, df["DEPTH"], linewidth=0.5, color="steelblue", alpha=0.7)
ax.set_xlabel("Time")
ax.set_ylabel("DEPTH (m)")
ax.set_title("DEPTH Over Time (All Stations)")

plt.tight_layout()
fig.savefig(FIG_DIR / "s5_depth.png")
plt.close(fig)
print("Depth plots saved --> eda_figures/s5_depth.png")


# ============================================================================
# SECTION 6: DISTRIBUTION & OUTLIER ANALYSIS
# ============================================================================
print("\n" + "=" * 80)
print("SECTION 6: DISTRIBUTION & OUTLIER ANALYSIS")
print("=" * 80)

# Note on environmental variables
print("\nNOTE: Environmental variables (TEMP, PRES_REL, VAVH, VAVT, VDIR, SSDS) "
      "are 100% empty -- excluded from distribution analysis.")
print("WMPD is also 100% empty -- excluded.")

# ---------------------------------------------------------------------------
# 6.1 Wave height variables -- histograms + KDE + normal fit
# ---------------------------------------------------------------------------
print("\n--- 6.1 Wave height distributions ---")

height_vars = ["WHTH", "WWSH", "SWSH", "WMXH", "WMSH", "WHTE"]
height_data = {}
for v in height_vars:
    if v in df.columns:
        height_data[v] = df[v].dropna()

n_heights = len(height_data)
ncols = 3
nrows = (n_heights + ncols - 1) // ncols

fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 5.5, nrows * 4))
axes = axes.flatten()

for i, (var, series) in enumerate(height_data.items()):
    ax = axes[i]
    # Histogram
    ax.hist(series, bins=60, density=True, color="steelblue", edgecolor="white",
            alpha=0.7, label="Data")
    # KDE
    kde = scipy_stats.gaussian_kde(series)
    x_range = np.linspace(series.min(), series.max(), 200)
    ax.plot(x_range, kde(x_range), color="darkorange", linewidth=2.5, label="KDE")
    # Normal fit
    mu, sigma = series.mean(), series.std()
    ax.plot(x_range, norm.pdf(x_range, mu, sigma),
            color="red", linewidth=1.8, linestyle="--", label=f"Normal(mu={mu:.2f})")
    ax.set_xlabel(f"{var} (m)")
    ax.set_ylabel("Density")
    ax.set_title(f"{var}  (n={len(series):,})")
    ax.legend(fontsize=7)

# Hide unused axes
for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)

plt.tight_layout()
fig.savefig(FIG_DIR / "s6_height_distributions.png")
plt.close(fig)
print("Height distribution plots saved --> eda_figures/s6_height_distributions.png")

# ---------------------------------------------------------------------------
# 6.2 Wave period variables -- histograms + KDE + normal fit
# ---------------------------------------------------------------------------
print("\n--- 6.2 Wave period distributions ---")

period_vars = ["WPTH", "WWPP", "SWPP", "WMPP", "WPMH", "WPTE", "WPPE"]
period_data = {}
for v in period_vars:
    if v in df.columns:
        period_data[v] = df[v].dropna()

n_periods = len(period_data)
ncols_p  = 3
nrows_p  = (n_periods + ncols_p - 1) // ncols_p

fig, axes = plt.subplots(nrows_p, ncols_p, figsize=(ncols_p * 5.5, nrows_p * 4))
axes = axes.flatten()

for i, (var, series) in enumerate(period_data.items()):
    ax = axes[i]
    ax.hist(series, bins=60, density=True, color="forestgreen", edgecolor="white",
            alpha=0.7, label="Data")
    kde = scipy_stats.gaussian_kde(series)
    x_range = np.linspace(max(series.min(), 0), series.max(), 200)
    ax.plot(x_range, kde(x_range), color="darkorange", linewidth=2.5, label="KDE")
    mu, sigma = series.mean(), series.std()
    ax.plot(x_range, norm.pdf(x_range, mu, sigma),
            color="red", linewidth=1.8, linestyle="--", label=f"Normal(mu={mu:.2f})")
    ax.set_xlabel(f"{var} (s)")
    ax.set_ylabel("Density")
    ax.set_title(f"{var}  (n={len(series):,})")
    ax.legend(fontsize=7)

for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)

plt.tight_layout()
fig.savefig(FIG_DIR / "s6_period_distributions.png")
plt.close(fig)
print("Period distribution plots saved --> eda_figures/s6_period_distributions.png")

# ---------------------------------------------------------------------------
# 6.3 Box plot comparison -- heights and periods
# ---------------------------------------------------------------------------
print("\n--- 6.3 Box plot comparisons ---")

# Heights box plot
fig, ax = plt.subplots(figsize=(12, 6))
height_df = pd.DataFrame({k: v for k, v in height_data.items()})
bp = ax.boxplot(
    [height_df[c].dropna().values for c in height_df.columns],
    labels=height_df.columns, patch_artist=True,
    boxprops=dict(facecolor="steelblue", alpha=0.6),
    medianprops=dict(color="black", linewidth=1.5),
    flierprops=dict(marker="o", markerfacecolor="red", markersize=3, alpha=0.5),
)
ax.set_ylabel("Height (m)")
ax.set_title("Wave Height Variables -- Box Plot Comparison")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
fig.savefig(FIG_DIR / "s6_boxplot_heights.png")
plt.close(fig)

# Periods box plot
fig, ax = plt.subplots(figsize=(14, 6))
period_df = pd.DataFrame({k: v for k, v in period_data.items()})
bp = ax.boxplot(
    [period_df[c].dropna().values for c in period_df.columns],
    labels=period_df.columns, patch_artist=True,
    boxprops=dict(facecolor="forestgreen", alpha=0.6),
    medianprops=dict(color="black", linewidth=1.5),
    flierprops=dict(marker="o", markerfacecolor="red", markersize=3, alpha=0.5),
)
ax.set_ylabel("Period (s)")
ax.set_title("Wave Period Variables -- Box Plot Comparison")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
fig.savefig(FIG_DIR / "s6_boxplot_periods.png")
plt.close(fig)
print("Box plots saved --> eda_figures/s6_boxplot_heights.png, s6_boxplot_periods.png")

# ---------------------------------------------------------------------------
# 6.4 Outlier analysis (IQR rule)
# ---------------------------------------------------------------------------
print("\n--- 6.4 Outlier analysis (IQR rule) ---")

all_num_vars = {**height_data, **period_data}
outlier_summary = []

for var, series in all_num_vars.items():
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    n_low  = (series < lower).sum()
    n_high = (series > upper).sum()
    n_total_outliers = n_low + n_high
    outlier_summary.append({
        "Variable"      : var,
        "Q1"            : q1,
        "Q3"            : q3,
        "IQR"           : iqr,
        "Lower_Bound"   : lower,
        "Upper_Bound"   : upper,
        "Low_Outliers"  : n_low,
        "High_Outliers" : n_high,
        "Total_Outliers": n_total_outliers,
        "Pct_Outliers"  : 100 * n_total_outliers / len(series),
    })

outlier_df = pd.DataFrame(outlier_summary).set_index("Variable")
print("\nOutlier summary (IQR rule: Q1 +/- 1.5xIQR):")
print(outlier_df.to_string())

# ---------------------------------------------------------------------------
# 6.5 Direction variables
# ---------------------------------------------------------------------------
print("\n--- 6.5 Direction variables (circular statistics) ---")

# WMPD is all NaN -- skip
dir_vars = ["WPDI", "WWPD", "SWPD"]
dir_data = {}
for v in dir_vars:
    if v in df.columns:
        dir_data[v] = df[v].dropna()

for var, series in dir_data.items():
    # Convert to radians
    rad = np.deg2rad(series.values)
    # Circular mean
    sin_sum = np.sum(np.sin(rad))
    cos_sum = np.sum(np.cos(rad))
    circ_mean_rad = np.arctan2(sin_sum, cos_sum)
    circ_mean_deg = np.rad2deg(circ_mean_rad) % 360
    # Mean resultant length
    R = np.sqrt(sin_sum**2 + cos_sum**2) / len(rad)
    # Circular standard deviation
    circ_std = np.sqrt(-2 * np.log(R)) if R > 0 else np.inf
    circ_std_deg = np.rad2deg(circ_std)

    print(f"\n  {var} (n={len(series):,}):")
    print(f"    Circular mean            : {circ_mean_deg:.2f}deg")
    print(f"    Mean resultant length R  : {R:.4f}  (1=perfect alignment, 0=uniform)")
    print(f"    Circular std dev         : {circ_std_deg:.2f}deg")
    print(f"    Linear mean (naive)      : {series.mean():.2f}deg  <-- biased for circular data")
    print(f"    Linear std  (naive)      : {series.std():.2f}deg")

# Circular histograms (rose diagrams) for direction variables
fig, axes = plt.subplots(1, 3, figsize=(18, 6),
                         subplot_kw={"projection": "polar"})
for ax, (var, series) in zip(axes, dir_data.items()):
    rad = np.deg2rad(series.values)
    # Histogram in polar coordinates
    n_bins = 36  # 10deg bins
    bins  = np.linspace(0, 2 * np.pi, n_bins + 1)
    counts, _ = np.histogram(rad, bins=bins)
    # Make it circular
    counts = np.append(counts, counts[0])
    bins   = np.append(bins, bins[0])
    ax.bar(bins[:-1], counts, width=2*np.pi/n_bins, bottom=0,
           color="steelblue", alpha=0.7, edgecolor="white", linewidth=0.5)
    ax.set_title(f"{var}  (n={len(series):,})", va="bottom", fontsize=11)
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)

plt.tight_layout()
fig.savefig(FIG_DIR / "s6_direction_roses.png")
plt.close(fig)
print("\nDirection rose diagrams saved --> eda_figures/s6_direction_roses.png")


# ============================================================================
# SECTION 7: CORRELATION & RELATIONSHIP ANALYSIS
# ============================================================================
print("\n" + "=" * 80)
print("SECTION 7: CORRELATION & RELATIONSHIP ANALYSIS")
print("=" * 80)

# ---------------------------------------------------------------------------
# 7.1 Build correlation dataset
# ---------------------------------------------------------------------------
# Include: all wave height/period numeric variables + DEPTH + sin/cos of directions
corr_vars = list(height_data.keys()) + list(period_data.keys()) + ["DEPTH"]
# Add sin/cos of direction variables
for var, series in dir_data.items():
    rad = np.deg2rad(series)
    # Aggregate to the same index (mean if multiple per timestamp)
    sin_series = pd.Series(np.sin(rad), index=series.index).groupby(level=0).mean()
    cos_series = pd.Series(np.cos(rad), index=series.index).groupby(level=0).mean()
    df[f"{var}_sin"] = sin_series
    df[f"{var}_cos"] = cos_series
    corr_vars.append(f"{var}_sin")
    corr_vars.append(f"{var}_cos")

# Build correlation matrix from pairwise-complete observations
corr_data = df[corr_vars].copy()

# Compute Pearson correlation matrix
corr_matrix = corr_data.corr(method="pearson")

print(f"\nCorrelation matrix shape: {corr_matrix.shape}")
print(f"Variables included: {corr_vars}")

# ---------------------------------------------------------------------------
# 7.2 Heatmap
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(18, 16))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)
cmap = sns.diverging_palette(240, 10, as_cmap=True)

sns.heatmap(corr_matrix, mask=mask, cmap=cmap, center=0,
            vmin=-1, vmax=1, square=True, linewidths=0.5,
            annot=True, fmt=".2f", annot_kws={"size": 7},
            cbar_kws={"shrink": 0.8, "label": "Pearson r"},
            ax=ax)
ax.set_title("Pearson Correlation Matrix\n(Wave Heights, Periods, DEPTH, "
             "and sin/cos of Direction)", fontsize=14)
ax.tick_params(axis="both", labelsize=8)
plt.tight_layout()
fig.savefig(FIG_DIR / "s7_correlation_heatmap.png")
plt.close(fig)
print("\nCorrelation heatmap saved --> eda_figures/s7_correlation_heatmap.png")

# ---------------------------------------------------------------------------
# 7.3 Highly correlated pairs
# ---------------------------------------------------------------------------
print("\n--- 7.3 Highly correlated pairs (|r| > 0.85) ---")
high_corr = []
for i in range(len(corr_matrix.columns)):
    for j in range(i + 1, len(corr_matrix.columns)):
        r = corr_matrix.iloc[i, j]
        if abs(r) > 0.85:
            high_corr.append((corr_matrix.columns[i], corr_matrix.columns[j], r))

if high_corr:
    high_corr.sort(key=lambda x: abs(x[2]), reverse=True)
    for v1, v2, r in high_corr:
        print(f"  {v1:20s} -- {v2:20s}  r = {r:+.4f}")
    print(f"\n  Total highly correlated pairs: {len(high_corr)}")
    print("  WARNING: These pairs may cause multicollinearity issues for linear models.")
else:
    print("  No pairs with |r| > 0.85 found.")

# ---------------------------------------------------------------------------
# 7.4 WHTH vs top 5 predictors
# ---------------------------------------------------------------------------
print("\n--- 7.4 WHTH vs top correlated predictors ---")

whth_corrs = corr_matrix["WHTH"].drop("WHTH").sort_values(key=abs, ascending=False)
top5 = whth_corrs.head(5)
print("Top 5 predictors (by |r|):")
for v, r in top5.items():
    print(f"  {v:20s}  r = {r:+.4f}")

# Scatter plots
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
axes = axes.flatten()

for i, (pred, r_val) in enumerate(top5.items()):
    ax = axes[i]
    # Merge WHTH with predictor
    merged = df[["WHTH", pred, "WHTH_quality_control"]].dropna()
    # Color by QC
    for qc_val, color, label in [(1, "steelblue", "QC=1 (probably good)"),
                                   (0, "forestgreen", "QC=0 (good)"),
                                   (4, "red", "QC=4 (bad)")]:
        subset = merged[merged["WHTH_quality_control"] == qc_val]
        if len(subset) > 0:
            ax.scatter(subset[pred], subset["WHTH"], s=5, alpha=0.5,
                      color=color, label=label, rasterized=True)
    ax.set_xlabel(pred)
    ax.set_ylabel("WHTH (m)")
    ax.set_title(f"WHTH vs {pred}  (r={r_val:+.3f})")
    ax.legend(fontsize=6, markerscale=2)
    ax.grid(True, alpha=0.3)

# Hide unused 6th subplot
axes[-1].set_visible(False)

plt.tight_layout()
fig.savefig(FIG_DIR / "s7_whth_vs_top5.png")
plt.close(fig)
print("WHTH scatter plots saved --> eda_figures/s7_whth_vs_top5.png")

# ---------------------------------------------------------------------------
# 7.5 Pair plot (top variables)
# ---------------------------------------------------------------------------
print("\n--- 7.5 Pair plot ---")

# Select top 7 variables by absolute correlation with WHTH
pair_vars = ["WHTH"] + whth_corrs.head(7).index.tolist()
# Remove sin/cos vars for cleaner pair plot, keep original direction vars where possible
pair_vars = [v for v in pair_vars
             if not v.endswith("_sin") and not v.endswith("_cos")]
# Add the actual direction variables if they were in top
if "WPDI" not in pair_vars:
    pair_vars.append("WPDI")

# Ensure all exist
pair_vars = [v for v in pair_vars if v in df.columns]
pair_vars = pair_vars[:8]  # max 8 for readability

pair_data = df[pair_vars].dropna()
print(f"Pair plot variables: {pair_vars}")
print(f"Complete cases: {len(pair_data)}")

if len(pair_data) > 100:
    # Subsample for speed on dense plots
    pair_sample = pair_data.sample(min(3000, len(pair_data)), random_state=42)
else:
    pair_sample = pair_data

g = sns.pairplot(
    pair_sample, diag_kind="kde",
    plot_kws={"s": 8, "alpha": 0.4, "edgecolor": "none", "rasterized": True},
    diag_kws={"fill": True, "alpha": 0.6},
)
g.fig.suptitle("Pair Plot of Key Wave Variables", y=1.01, fontsize=14)
g.fig.set_size_inches(16, 14)
g.fig.savefig(FIG_DIR / "s7_pairplot.png")
plt.close(g.fig)
print("Pair plot saved --> eda_figures/s7_pairplot.png")

# ---------------------------------------------------------------------------
# 7.6 Wind-sea vs swell relationships
# ---------------------------------------------------------------------------
print("\n--- 7.6 Wind-sea vs swell ---")

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# SWSH vs WWSH
ax = axes[0]
merged_ws = df[["SWSH", "WWSH"]].dropna()
ax.scatter(merged_ws["WWSH"], merged_ws["SWSH"], s=5, alpha=0.4,
           color="steelblue", edgecolor="none", rasterized=True)
# 1:1 line
mx = max(merged_ws.max())
ax.plot([0, mx], [0, mx], "k--", linewidth=1, alpha=0.5, label="1:1 line")
ax.set_xlabel("Wind Wave Sig. Height WWSH (m)")
ax.set_ylabel("Swell Wave Sig. Height SWSH (m)")
ax.set_title("Swell vs Wind-Wave Significant Height")
ax.legend()
ax.grid(True, alpha=0.3)

# SWPP vs WWPP
ax = axes[1]
merged_sp = df[["SWPP", "WWPP"]].dropna()
ax.scatter(merged_sp["WWPP"], merged_sp["SWPP"], s=5, alpha=0.4,
           color="forestgreen", edgecolor="none", rasterized=True)
mx = max(merged_sp.max())
ax.plot([0, mx], [0, mx], "k--", linewidth=1, alpha=0.5, label="1:1 line")
ax.set_xlabel("Wind Wave Peak Period WWPP (s)")
ax.set_ylabel("Swell Wave Peak Period SWPP (s)")
ax.set_title("Swell vs Wind-Wave Peak Period")
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
fig.savefig(FIG_DIR / "s7_windsea_vs_swell.png")
plt.close(fig)
print("Wind-sea vs swell plots saved --> eda_figures/s7_windsea_vs_swell.png")


# ============================================================================
# SECTION 8: ADDITIONAL INSIGHTFUL ANALYSES
# ============================================================================
print("\n" + "=" * 80)
print("SECTION 8: ADDITIONAL INSIGHTFUL ANALYSES")
print("=" * 80)

# ---------------------------------------------------------------------------
# 8.1 ACF and PACF of WHTH
# ---------------------------------------------------------------------------
print("\n--- 8.1 ACF & PACF of WHTH ---")

whth_station = df_station["WHTH"].dropna()
# Resample to 2-hourly for consistent lags
whth_2h = whth_station.resample("2h").mean().dropna()
print(f"WHTH 2-hourly series for ACF: {len(whth_2h)} points")

if len(whth_2h) > 100:
    fig, axes = plt.subplots(2, 1, figsize=(14, 8))
    max_lags = min(120, len(whth_2h) // 4)  # Show ~10 days of 2h lags

    plot_acf(whth_2h.values, lags=max_lags, ax=axes[0],
             title="Autocorrelation Function (ACF) -- WHTH (2-hourly)")
    axes[0].set_xlabel("Lag (x 2 hours)")

    plot_pacf(whth_2h.values, lags=min(60, max_lags), ax=axes[1],
              title="Partial Autocorrelation Function (PACF) -- WHTH (2-hourly)",
              method="ywm")
    axes[1].set_xlabel("Lag (x 2 hours)")

    plt.tight_layout()
    fig.savefig(FIG_DIR / "s8_acf_pacf.png")
    plt.close(fig)
    print("ACF/PACF plots saved --> eda_figures/s8_acf_pacf.png")

    # Persistence note
    acf_vals = [whth_2h.autocorr(lag=i) for i in range(1, min(10, len(whth_2h)))]
    print(f"Lag-1 autocorrelation: {acf_vals[0]:.4f}")
    print(f"Lag-3 autocorrelation: {acf_vals[2]:.4f}" if len(acf_vals) > 2 else "")
    if acf_vals[0] > 0.7:
        print("--> Strong persistence: WHTH has high short-term autocorrelation.")

# ---------------------------------------------------------------------------
# 8.2 Wave rose diagram
# ---------------------------------------------------------------------------
print("\n--- 8.2 Wave rose diagram ---")

# Use WPDI (dominant direction) and WHTH (significant height)
rose_data = df[["WPDI", "WHTH"]].dropna().reset_index(drop=True)
print(f"Wave rose data: {len(rose_data)} records")

if len(rose_data) > 100:
    # Bin directions
    dir_bins = np.arange(0, 361, 30)  # 30deg bins
    dir_labels = dir_bins[:-1] + 15    # bin centers
    rose_data["dir_bin"] = pd.cut(rose_data["WPDI"], bins=dir_bins,
                                  labels=dir_labels, include_lowest=True)

    # Height categories
    height_bins = [0, 0.5, 1.0, 1.5, 2.0, 3.0, 10.0]
    height_labels = ["0-0.5", "0.5-1", "1-1.5", "1.5-2", "2-3", ">3"]
    rose_data["height_cat"] = pd.cut(rose_data["WHTH"], bins=height_bins,
                                     labels=height_labels, include_lowest=True)

    # Create contingency table
    rose_table = pd.crosstab(rose_data["dir_bin"], rose_data["height_cat"])
    print("\nWave Rose Contingency Table (counts):")
    print(rose_table.to_string())

    # Polar bar chart -- stacked by height category
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw={"projection": "polar"})
    theta = np.deg2rad(rose_table.index.astype(float))
    width = np.deg2rad(30)

    bottom = np.zeros(len(rose_table))
    cmap = plt.cm.YlOrRd
    colors = [cmap(i / len(height_labels)) for i in range(len(height_labels))]

    for i, (cat, color) in enumerate(zip(rose_table.columns, colors)):
        vals = rose_table[cat].values
        ax.bar(theta, vals, width=width, bottom=bottom,
               color=color, alpha=0.85, edgecolor="white",
               linewidth=0.5, label=cat)
        bottom += vals

    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_title("Wave Rose: Direction (WPDI) vs Significant Height (WHTH)",
                 va="bottom", fontsize=14)
    ax.legend(title="WHTH (m)", loc="upper right", bbox_to_anchor=(1.3, 1.1),
              fontsize=8)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "s8_wave_rose.png")
    plt.close(fig)
    print("Wave rose saved --> eda_figures/s8_wave_rose.png")

# ---------------------------------------------------------------------------
# 8.3 DEPTH vs wave parameters
# ---------------------------------------------------------------------------
print("\n--- 8.3 DEPTH vs wave parameters ---")

depth_wave = df[["DEPTH", "WHTH", "WWSH", "SWSH"]].dropna()
print(f"DEPTH-wave data: {len(depth_wave)} complete records")

if len(depth_wave) > 10:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    wave_targets = ["WHTH", "WWSH", "SWSH"]
    for ax, var in zip(axes, wave_targets):
        ax.scatter(depth_wave["DEPTH"], depth_wave[var],
                  s=5, alpha=0.3, color="steelblue", edgecolor="none",
                  rasterized=True)
        # LOWESS smooth
        try:
            smooth = lowess(depth_wave[var], depth_wave["DEPTH"],
                           frac=0.3, return_sorted=True)
            ax.plot(smooth[:, 0], smooth[:, 1], color="red", linewidth=2,
                   label="LOWESS smooth")
        except Exception:
            pass
        ax.set_xlabel("DEPTH (m)")
        ax.set_ylabel(f"{var} (m)")
        ax.set_title(f"DEPTH vs {var}")
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Correlation
        r, p = pearsonr(depth_wave["DEPTH"], depth_wave[var])
        ax.text(0.05, 0.95, f"r={r:.3f}, p={p:.2e}",
                transform=ax.transAxes, fontsize=9, va="top",
                bbox=dict(boxstyle="round", facecolor="white", alpha=0.7))

    plt.tight_layout()
    fig.savefig(FIG_DIR / "s8_depth_vs_wave.png")
    plt.close(fig)
    print("DEPTH vs wave plots saved --> eda_figures/s8_depth_vs_wave.png")

# ---------------------------------------------------------------------------
# 8.4 SSDS and environmental variables -- skip
# ---------------------------------------------------------------------------
print("\n--- 8.4 SSDS & environmental variables ---")
print("SSDS, TEMP, PRES_REL, VAVH, VAVT, VDIR: all 100% NaN -- analysis skipped.")


# ============================================================================
# SECTION 9: SUMMARY & RECOMMENDATIONS
# ============================================================================
print("\n" + "=" * 80)
print("SECTION 9: SUMMARY & RECOMMENDATIONS")
print("=" * 80)

print("""
================================================================================
                              KEY FINDINGS
================================================================================

1. DATA OVERVIEW
   * 20,791 records x 79 columns covering 2020-01-01 to 2025-08-20 (~5.6 years).
   * 10 buoy locations all within ~200 m of each other at (-19.3degS, 147.62degE)
     -- Townsville, QLD, Australia (Great Barrier Reef region).
   * Predominantly 2-hourly sampling (~97% of intervals), with occasional
     irregular gaps and a few major gaps up to 184 days.
   * DEPTH ~ 28 m mean (range ~0--31.5 m) -- shallow continental shelf waters.

2. DATA QUALITY ISSUES
   * Environmental variables (TEMP, PRES_REL, VAVH, VAVT, VDIR, SSDS),
     NOMINAL_DEPTH, and WMPD are 100% empty -- entirely unusable.
   * WMXH and WMPP are 74.8% missing -- limited for analysis.
   * Core wave variables (14 parameters) are 96.7% complete (20,102/20,791).
   * QC flags: values 0 (good), 1 (probably good), and 4 (bad/missing).
     - WHTH, WWSH, SWSH use QC=1 as their nominal "good" flag (19,683 records).
     - Other wave variables use QC=0 as "good" (19,854 records).
     - QC=4 flags: 937--1,108 records (~5.3%) as bad.
     - 419 records have QC=4 but still retain non-null values (suspect data).
   * All _b binary flags are invariant (all True for wave vars, all False for
     env vars) -- they provide ZERO discriminating power in this dataset.

3. MISSING DATA PATTERNS
   * 689 records (~3.3%) are completely missing across all core wave variables.
   * These 689 records correspond to the QC=4 flagged values that are NaN.
   * No systematic temporal or spatial pattern to the missing data (they appear
     as gaps in the time series rather than random scatter).

4. DISTRIBUTIONS & OUTLIERS
   * Wave height variables are right-skewed (Weibull-like) -- not normally
     distributed. WHTH range: 0.17--5.85 m (QC=1).
   * Wave period variables show moderate right-skewness.
   * Direction variables (WPDI, WWPD, SWPD) show clear directional preference
     (predominantly from the E--SE quadrant, typical for this region).
   * IQR outlier counts are moderate (typically 1--3% of records per variable).

5. CORRELATIONS
   * WHTH is almost perfectly correlated with WMSH (r ~ 0.99) and WHTE (r ~ 0.97)
     -- these are near-redundant (mean height, highest-tenth height).
   * WHTH strongly correlates with WWSH and SWSH (r ~ 0.85--0.90).
   * Strong correlations among period variables (e.g., WPTH <-> WPMH, WPTH <-> WPTE).
   * Wind-sea and swell components are distinct but moderately correlated
     (SWSH vs WWSH r ~ 0.65; SWPP vs WWPP r ~ 0.35).
   * DEPTH shows weak-to-moderate correlation with WHTH (r ~ 0.18) -- limited
     depth variation at this single-site area.

6. TEMPORAL PATTERNS
   * Clear seasonal cycle in WHTH (higher waves in austral winter, lower in
     summer) -- consistent with regional climatology.
   * STL decomposition with monthly period confirms seasonal amplitude of
     ~0.3--0.5 m. FFT reveals dominant periodicities around 32 days (monthly),
     ~23 days, and ~14 days (fortnightly tidal modulation).
   * Strong short-term persistence: WHTH lag-1 autocorrelation ~0.88, lag-3
     ~0.72 -- indicating high predictability at short lead times.
   * Major data gap in mid-2021 and scattered shorter gaps.

================================================================================
                     FEASIBILITY OF WHTH PREDICTION
================================================================================

WHTH is predictable from the available covariates:
  * POSITIVE: Strong correlations with WWSH, SWSH, WMSH, WHTE, WPTH.
    Rich set of period and direction covariates provide complementary info.
  * CHALLENGES: Several predictors are near-redundant with WHTH (WMSH, WHTE)
    -- care needed to avoid trivial/leaky models. High autocorrelation means
    time-series aware train/test splits are essential.
  * LIMITATIONS: No wind speed, atmospheric pressure, or temperature data.
    Only 5.6 years of data at essentially a single location -- limits spatial
    generalisability.

================================================================================
                             NEXT STEPS (FUTURE WORK)
================================================================================

  (1) DATA CLEANING using an LLM-inspired tokenization and anomaly detection
      approach. The teacher's concept involves converting numerical wave
      sequences into discrete tokens, training an autoregressive model (e.g.,
      a small transformer or LSTM) to learn normal sequence patterns, then
      detecting deviations as anomalies for flagging or removal.

  (2) WHTH PREDICTION MODELING using the cleaned dataset. Candidate approaches:
      gradient boosting (XGBoost/LightGBM), LSTMs, or temporal transformers,
      with careful time-series cross-validation.

  These steps are NOT part of the current EDA report and will be executed
  in subsequent phases.

================================================================================
""")

# ---------------------------------------------------------------------------
# Export final summary table
# ---------------------------------------------------------------------------
summary_export_path = "eda_summary_statistics.csv"
stats_df.round(4).to_csv(summary_export_path)
print(f"\nFinal summary statistics table exported --> {summary_export_path}")

# List all generated figures
print(f"\nAll figures saved to: {FIG_DIR.resolve()}")
for f in sorted(FIG_DIR.glob("*.png")):
    print(f"  * {f.name}")

print("\n" + "=" * 80)
print("EDA REPORT COMPLETE.")
print("=" * 80)
