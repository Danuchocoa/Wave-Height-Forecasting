#!/usr/bin/env python3
"""
export_for_hpc.py — Adapter between the preprocessing pipeline and the HPC pipeline.

Takes the merged dataset produced by merge_and_report.py (merged_wave_data.csv)
and writes the file the HPC pipeline expects at the repo root:
    cleaned_data_merged.csv

The HPC toolchain (hpc/scripts/upload_data.*, hpc/scripts/run_job.slurm) hardcodes
this filename, so this script is the single producer of the HPC input contract.

Usage:
  python scripts/export_for_hpc.py --skip-merge
  python scripts/export_for_hpc.py --merge            # run merge_and_report.py first
  python scripts/export_for_hpc.py --station "-19.3 147.62 28"

Required input columns (18): TIME, WHTH, WHTE, WMSH, WWSH, SWSH, WPPE, WWPP, SWPP,
WPTH, WPMH, WPTE, WPDI, WWPD, SWPD, DEPTH, LATITUDE, LONGITUDE
(WWPP/SWPP are required because hpc/src/run_pipeline.py's FEATURE_BASE includes
them — omitting them would silently change the feature matrix and break
scaler/checkpoint compatibility.)
"""

import argparse, subprocess, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent          # scripts/
REPO = ROOT.parent                               # repo root
MERGED_CSV = ROOT / "merged_wave_data.csv"
MERGE_SCRIPT = ROOT / "merge_and_report.py"

REQUIRED_COLS = ["TIME", "WHTH", "WHTE", "WMSH", "WWSH", "SWSH", "WPPE", "WWPP",
                 "SWPP", "WPTH", "WPMH", "WPTE", "WPDI", "WWPD", "SWPD", "DEPTH",
                 "LATITUDE", "LONGITUDE"]

# Same rounding semantics as hpc/src/run_pipeline.py (kept local on purpose —
# the adapter must stay dependency-free from the hpc/ tree)
LAT_PREC, LON_PREC, DEPTH_PREC = 3, 3, 0
NO_COORD = "no_coords"


def station_key_of(lat, lon, depth):
    if pd.isna(lat) or pd.isna(lon):
        return NO_COORD
    d = round(float(depth), DEPTH_PREC) if pd.notna(depth) else float("nan")
    return (round(float(lat), LAT_PREC), round(float(lon), LON_PREC), d)


def station_label(key):
    if key == NO_COORD:
        return NO_COORD
    lat, lon, d = key
    d_str = f"{d:.0f}" if not np.isnan(d) else "nan"
    return f"{lat:.3f}_{lon:.3f}_{d_str}"


def run_merge():
    print(f"Running: {MERGE_SCRIPT}")
    result = subprocess.run([sys.executable, str(MERGE_SCRIPT)], cwd=str(ROOT))
    if result.returncode != 0:
        print(f"ERROR: merge_and_report.py exited with code {result.returncode}")
        sys.exit(result.returncode)


def main():
    parser = argparse.ArgumentParser(
        description="Export the merged dataset for the HPC pipeline (cleaned_data_merged.csv)")
    parser.add_argument("--merge", action="store_true",
                        help="run scripts/merge_and_report.py first")
    parser.add_argument("--skip-merge", action="store_true",
                        help="do not run/offer merge; fail if merged_wave_data.csv is missing")
    parser.add_argument("--station", default=None,
                        help="optional single-station filter: 'LAT LON [DEPTH]' (e.g. '-19.3 147.62 28')")
    parser.add_argument("--output", default=str(REPO),
                        help="output directory (default: repo root)")
    args = parser.parse_args()

    # ------------------------------------------------------------------ merge
    if args.merge:
        run_merge()
    if not MERGED_CSV.exists():
        if args.skip_merge:
            print(f"ERROR: {MERGED_CSV.name} not found in {ROOT}")
            print(f"Run first:  python {MERGE_SCRIPT.name}")
            sys.exit(1)
        if sys.stdin.isatty():
            answer = input(f"{MERGED_CSV.name} not found. Run merge_and_report.py now? [y/N] ")
            if answer.strip().lower() == "y":
                run_merge()
            else:
                print("Aborted.")
                sys.exit(1)
        else:
            print(f"ERROR: {MERGED_CSV.name} not found (non-interactive).")
            print(f"Run first:  python {MERGE_SCRIPT.name}")
            print(f"Or:         python export_for_hpc.py --merge")
            sys.exit(1)

    # ---------------------------------------------------------------- validate
    df = pd.read_csv(MERGED_CSV, low_memory=False, na_values=[""])
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        print(f"ERROR: merged data is missing {len(missing)} required column(s):")
        print(f"  {missing}")
        print("The HPC pipeline needs all of:")
        print(f"  {REQUIRED_COLS}")
        sys.exit(1)
    df = df[REQUIRED_COLS].copy()
    df["TIME"] = pd.to_datetime(df["TIME"], errors="coerce")

    # ------------------------------------------------------------ station info
    for c in ("LATITUDE", "LONGITUDE", "DEPTH"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    n_before = len(df)
    df = df.dropna(subset=["LATITUDE", "LONGITUDE"])
    n_dropped = n_before - len(df)
    df["station_key"] = [station_key_of(*v)
                         for v in df[["LATITUDE", "LONGITUDE", "DEPTH"]].itertuples(index=False, name=None)]
    stations = df.groupby("station_key", sort=False)

    # ----------------------------------------------------------- station filter
    if args.station is not None:
        parts = [float(p) for p in args.station.split()]
        if len(parts) not in (2, 3):
            print("ERROR: --station expects 'LAT LON [DEPTH]'")
            sys.exit(1)
        target = station_key_of(parts[0], parts[1], parts[2] if len(parts) == 3 else float("nan"))
        if target == NO_COORD:
            df = df[df["station_key"] == NO_COORD]
        else:
            def _match(k):
                if k == NO_COORD:
                    return False
                if k[:2] != target[:2]:
                    return False
                if (not np.isnan(target[2])) and (not np.isnan(k[2])) and k[2] != target[2]:
                    return False
                return True
            df = df[df["station_key"].map(_match)]
        if len(df) == 0:
            print("ERROR: --station filter matched no rows. Available stations:")
            for key, n in stations.size().head(10).items():
                print(f"  {station_label(key):30s} {n:,} rows")
            sys.exit(1)
        print(f"Station filter applied: {station_label(target)} ({len(df):,} rows)")

    # ------------------------------------------------------------------ export
    out_path = Path(args.output) / "cleaned_data_merged.csv"
    df = df.sort_values("TIME").drop(columns=["station_key"])
    df.to_csv(out_path, index=False)

    print("=" * 70)
    print("HPC EXPORT COMPLETE")
    print("=" * 70)
    print(f"Rows:        {len(df):,}")
    print(f"Stations:    {stations.ngroups}")
    if n_dropped:
        print(f"Dropped:     {n_dropped:,} rows with NaN coordinates")
    if df["TIME"].notna().any():
        print(f"Time range:  {df['TIME'].min()} -> {df['TIME'].max()}")
    print(f"Output:      {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
    print()
    print("Per-station row counts:")
    for key, n in stations.size().head(10).items():
        print(f"  {station_label(key):30s} {n:,} rows")
    if stations.ngroups > 10:
        print(f"  ... and {stations.ngroups - 10} more")
    print()
    print("Next steps:")
    print(f"  1. Upload:      powershell -File hpc/scripts/upload_data.ps1 -BunyaUser <user>")
    print(f"                  (or:  bash hpc/scripts/upload_data.sh)")
    print(f"  2. Submit job:  ssh bunya 'cd /scratch/user/$USER/imos_wave && sbatch scripts/run_job.slurm'")
    print(f"  3. Predict:     python hpc/src/run_pipeline.py --mode predict --input {out_path} "
          f"--output outputs --model gbr")


if __name__ == "__main__":
    main()
