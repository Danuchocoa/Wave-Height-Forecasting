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

# Shared mooring clustering with the HPC pipeline (M2) — single source of truth
HPC_SRC = Path(__file__).resolve().parent.parent / "hpc" / "src"
sys.path.insert(0, str(HPC_SRC))
from moorings import assign_moorings, MOORING_TOL_DEG, MOORING_PREC, NO_COORD_STATION as NO_COORD

ROOT = Path(__file__).resolve().parent          # scripts/
REPO = ROOT.parent                               # repo root
MERGED_CSV = ROOT / "merged_wave_data.csv"
MERGE_SCRIPT = ROOT / "merge_and_report.py"

REQUIRED_COLS = ["TIME", "WHTH", "WHTE", "WMSH", "WWSH", "SWSH", "WPPE", "WWPP",
                 "SWPP", "WPTH", "WPMH", "WPTE", "WPDI", "WWPD", "SWPD", "DEPTH",
                 "LATITUDE", "LONGITUDE"]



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
    df, mooring_map = assign_moorings(df)
    df["_mooring"] = df["station_key"]
    labels = {i: lab for _p, (i, lab) in mooring_map.items()}
    stations = df.groupby("_mooring", sort=False)

    # ----------------------------------------------------------- station filter
    if args.station is not None:
        parts = [float(p) for p in args.station.split()]
        if len(parts) not in (2, 3):
            print("ERROR: --station expects 'LAT LON [DEPTH]'")
            sys.exit(1)
        if len(parts) == 3:
            print("NOTE: DEPTH in --station is ignored (mooring identity is coordinate-based)")
        target = mooring_map.get((round(parts[0], MOORING_PREC), round(parts[1], MOORING_PREC)))
        if target is None:
            print("ERROR: --station point not near any mooring. Available moorings:")
            for key, lab in sorted(labels.items()):
                n = int((df["_mooring"] == key).sum())
                print(f"  {lab:28s} {n:,} rows")
            sys.exit(1)
        df = df[df["_mooring"] == target[0]]
        if len(df) == 0:
            print(f"ERROR: --station matched mooring {target[1]} but it has no rows")
            sys.exit(1)
        print(f"Mooring filter applied: {target[1]} ({len(df):,} rows)")

    # ------------------------------------------------------------------ export
    out_path = Path(args.output) / "cleaned_data_merged.csv"
    # N8: drop the partial-coverage anomaly columns (step1 ran on one source
    # file only — 17,815 NaN) and the internal mooring bookkeeping columns;
    # the pipeline does not consume any of them.
    dropped_extra = [c for c in ("anomaly_score", "anomaly_flag", "anomaly_score_z")
                     if c in df.columns]
    if dropped_extra:
        print(f"NOTE: dropping partial-coverage anomaly columns from the HPC contract: {dropped_extra}")
    df = df.sort_values("TIME").drop(columns=["_mooring", "station_key", "station_label"]
                                     + dropped_extra)
    df.to_csv(out_path, index=False)

    print("=" * 70)
    print("HPC EXPORT COMPLETE")
    print("=" * 70)
    print(f"Rows:        {len(df):,}")
    print(f"Moorings:    {stations.ngroups}")
    if n_dropped:
        print(f"Dropped:     {n_dropped:,} rows with NaN coordinates")
    if df["TIME"].notna().any():
        print(f"Time range:  {df['TIME'].min()} -> {df['TIME'].max()}")
    print(f"Output:      {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")
    print()
    print("Per-mooring row counts:")
    for key, n in stations.size().head(10).items():
        print(f"  {labels.get(key, NO_COORD):28s} {n:,} rows")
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
