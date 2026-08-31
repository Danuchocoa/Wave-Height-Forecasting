#!/usr/bin/env python3
"""
merge_and_report.py — Merge IMOS CSV files + Deduplicate + Generate EDA Report.

Usage:  python merge_and_report.py

Outputs:
  merged_wave_data.csv                Clean merged dataset
  merge_summary.txt                   Per-file stats + dedup counts
  IMOS_Wave_EDA_Report_Merged.pdf     Updated EDA report
  eda_figures_merged/                  Updated figures
"""

import os, sys, glob, warnings, subprocess
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent

# =========================================================================
# STEP 1: FIND & LOAD ALL IMOS CSV FILES
# =========================================================================
print("=" * 70)
print("STEP 1: Loading all IMOS CSV files")
print("=" * 70)

pattern = str(ROOT / "IMOS*Wave_time-series*.csv")
csv_files = sorted(glob.glob(pattern))

if not csv_files:
    print("ERROR: No IMOS CSV files found!")
    sys.exit(1)

print(f"Found {len(csv_files)} files:")
file_stats = {}

for f in csv_files:
    df = pd.read_csv(f, low_memory=False, na_values=[""])
    fname = Path(f).name
    file_stats[fname] = {
        "path": f,
        "records": len(df),
        "columns": len(df.columns),
        "dtypes": dict(df.dtypes.value_counts()),
    }
    print(f"  {fname:70s}  {len(df):,} rows x {len(df.columns)} cols")

# Verify column consistency
all_cols = []
for fname, info in file_stats.items():
    df = pd.read_csv(info["path"], low_memory=False, na_values=[""], nrows=0)
    all_cols.append(set(df.columns))

common_cols = all_cols[0]
for i, cols in enumerate(all_cols[1:], 1):
    common_cols &= cols
print(f"\nCommon columns across all files: {len(common_cols)}")

# Check for column mismatches
for i, (fname, info) in enumerate(file_stats.items()):
    df = pd.read_csv(info["path"], low_memory=False, na_values=[""], nrows=0)
    extra = set(df.columns) - common_cols
    missing = common_cols - set(df.columns)
    if extra or missing:
        print(f"  {fname}: extra={extra}, missing={missing}")

# =========================================================================
# STEP 2: MERGE & DEDUPLICATE
# =========================================================================
print("\n" + "=" * 70)
print("STEP 2: Merging and deduplicating")
print("=" * 70)

# Load all into single DataFrame
dfs = []
for fname, info in file_stats.items():
    df = pd.read_csv(info["path"], low_memory=False, na_values=[""])
    df["_source_file"] = fname  # track origin
    dfs.append(df)

merged = pd.concat(dfs, ignore_index=True, copy=False)
total_raw = len(merged)
print(f"Concatenated: {total_raw:,} records from {len(dfs)} files")

# ---- 1b: Fix dtypes (some wave vars become string after concat) ----
wave_cols = [
    "WPPE","WPDI","WWSH","WWPP","WWPD","SWSH","SWPP","SWPD",
    "WMXH","WMPP","WHTH","WPTH","WMSH","WPMH","WHTE","WPTE","WMPD",
    "VAVH","VAVT","VDIR","SSDS","TEMP","PRES_REL",
    "LATITUDE","LONGITUDE","DEPTH","NOMINAL_DEPTH",
]
for c in wave_cols:
    if c in merged.columns and merged[c].dtype == object:
        merged[c] = pd.to_numeric(merged[c], errors="coerce")
        print(f"  Fixed dtype: {c} -> float64")

# ---- 2a: Exact duplicates ----
n_before = len(merged)
merged = merged.drop_duplicates()
n_exact_dups = n_before - len(merged)
print(f"Exact duplicates removed: {n_exact_dups:,}")

# ---- 2b: Near-duplicates (same TIME, LAT, LON, DEPTH) ----
dup_keys = ["TIME", "LATITUDE", "LONGITUDE", "DEPTH"]

# Convert TIME to datetime for proper comparison
merged["TIME"] = pd.to_datetime(merged["TIME"], errors="coerce")

# Find groups with multiple rows sharing the same key
dup_mask = merged.duplicated(subset=dup_keys, keep=False)
dup_groups = merged[dup_mask].groupby(dup_keys)
n_conflict_groups = dup_groups.ngroups
n_conflicts = 0
print(f"Near-duplicate groups (same TIME/LAT/LON/DEPTH): {n_conflict_groups:,}")

if n_conflict_groups > 0:
    # Resolution strategy: keep row with best quality score
    qc_cols = [c for c in merged.columns if c.endswith("_quality_control")]

    def quality_score(row):
        """Count QC flags that indicate good data (0=good, 1=probably good)."""
        score = 0
        for c in qc_cols:
            val = row.get(c)
            if pd.notna(val) and val in (0, 1):
                score += 1
        return score

    # For each group, keep the row with the highest quality score
    keep_indices = []
    n_conflicts = 0

    for name, group in dup_groups:
        if len(group) == 1:
            keep_indices.append(group.index[0])
            continue

        # Compute quality scores
        scores = group.apply(quality_score, axis=1)
        best_idx = scores.idxmax()
        keep_indices.append(best_idx)
        n_conflicts += len(group) - 1

    # Drop all near-duplicate rows, then re-add the selected best ones
    merged_clean = merged[~dup_mask].copy()  # all unique rows
    best_rows = merged.loc[keep_indices]     # best from each conflict group
    # Only keep best rows that aren't already in merged_clean
    merged_clean = pd.concat([merged_clean, best_rows], ignore_index=True)
    merged_clean = merged_clean.drop_duplicates()  # safety

    print(f"Near-duplicate rows resolved: {n_conflicts:,} discarded "
          f"(kept best-QC from each of {n_conflict_groups:,} groups)")
else:
    merged_clean = merged.copy()

# Sort by TIME
merged_clean = merged_clean.sort_values("TIME").reset_index(drop=True)

# Drop tracking column
merged_clean = merged_clean.drop(columns=["_source_file"], errors="ignore")

final_count = len(merged_clean)
total_removed = total_raw - final_count
print(f"\nFinal merged dataset: {final_count:,} records")
print(f"Total removed: {total_removed:,} ({100*total_removed/total_raw:.1f}%)")
print(f"  - Exact duplicates: {n_exact_dups:,}")
print(f"  - Near-duplicate conflicts: {n_conflicts:,}")

# =========================================================================
# STEP 3: SAVE MERGED CSV
# =========================================================================
print("\n" + "=" * 70)
print("STEP 3: Saving merged dataset")
print("=" * 70)

merged_csv = ROOT / "merged_wave_data.csv"
merged_clean.to_csv(merged_csv, index=False)
file_size_mb = merged_csv.stat().st_size / 1e6
print(f"Saved: {merged_csv}  ({file_size_mb:.1f} MB)")

# =========================================================================
# STEP 4: MERGE SUMMARY
# =========================================================================
print("\n" + "=" * 70)
print("STEP 4: Writing merge summary")
print("=" * 70)

summary_lines = [
    "=" * 60,
    "IMOS Wave Data — Merge Summary",
    "=" * 60,
    f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
    "",
    "--- Input Files ---",
]
for fname, info in file_stats.items():
    summary_lines.append(f"  {fname}: {info['records']:,} records, {info['columns']} columns")

summary_lines.extend([
    "",
    "--- Merge Results ---",
    f"  Total raw records:        {total_raw:,}",
    f"  Exact duplicates removed: {n_exact_dups:,}",
    f"  Near-duplicate groups:    {n_conflict_groups:,}",
    f"  Near-duplicate rows resolved: ~{n_conflicts:,}",
    f"  Final merged records:     {final_count:,}",
    f"  Total removed:            {total_removed:,} ({100*total_removed/total_raw:.1f}%)",
    "",
    "--- Deduplication Strategy ---",
    "  Exact duplicates: dropped via pandas drop_duplicates()",
    "  Near-duplicates (same TIME/LAT/LON/DEPTH):",
    "    - Computed quality score = count of _quality_control flags in {0,1}",
    "    - Kept row with highest quality score per group",
    "    - Ties broken by first occurrence",
    "",
    "--- Data Cleaning Performed ---",
    "  - TIME column converted to datetime",
    "  - Empty strings converted to NaN",
    "  - Rows sorted by TIME",
    f"  - Output: {merged_csv.name}",
])

summary_txt = ROOT / "merge_summary.txt"
with open(summary_txt, "w") as f:
    f.write("\n".join(summary_lines))
print("\n".join(summary_lines))
print(f"\nSaved: {summary_txt}")

# =========================================================================
# STEP 5: GENERATE UPDATED EDA REPORT
# =========================================================================
print("\n" + "=" * 70)
print("STEP 5: Generating updated EDA report from merged data")
print("=" * 70)

eda_script = ROOT / "generate_merged_eda.py"
print(f"Running: {eda_script}")

result = subprocess.run(
    [sys.executable, str(eda_script)],
    cwd=str(ROOT),
    capture_output=True,
    text=True,
    timeout=600,
)

for line in (result.stdout + result.stderr).split("\n"):
    if line.strip():
        print(f"  {line.strip()}")

if result.returncode != 0:
    print(f"\nWARNING: EDA script exited with code {result.returncode}")
else:
    print(f"\nEDA report generated successfully.")

# =========================================================================
# VERIFY DELIVERABLES
# =========================================================================
print("\n" + "=" * 70)
print("VERIFICATION: Checking all deliverables")
print("=" * 70)

deliverables = [
    ROOT / "merged_wave_data.csv",
    ROOT / "merge_summary.txt",
    ROOT / "IMOS_Wave_EDA_Report_Merged.pdf",
    ROOT / "eda_figures_merged",
]

for d in deliverables:
    exists = d.exists()
    if d.is_dir():
        n_files = len(list(d.glob("*.png")))
        status = f"EXISTS ({n_files} figures)"
    else:
        size_kb = d.stat().st_size / 1024 if exists else 0
        status = f"EXISTS ({size_kb:.0f} KB)" if exists else "MISSING"
    print(f"  {'[OK]' if exists else '[!!]'} {d.name:45s} {status}")

print("\n" + "=" * 70)
print("MERGE & REPORT COMPLETE")
print("=" * 70)
