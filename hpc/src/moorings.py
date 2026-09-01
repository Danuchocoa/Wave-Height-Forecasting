#!/usr/bin/env python3
"""
moorings.py — Mooring identity clustering shared by run_pipeline.py and the
export adapter (scripts/export_for_hpc.py).

Coordinate micro-variants (GPS drift between deployments, ~0.001-0.007 deg)
are clustered into physical moorings with complete linkage. DEPTH is NOT part
of identity — it is a time-varying measurement and stays a feature.
t=0.01 deg (~1 km) gives a stable 7-mooring solution on the merged dataset.
"""

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fclusterdata

MOORING_TOL_DEG = 0.01
MOORING_PREC    = 3
NO_COORD_STATION = "no_coords"


def assign_moorings(df, log=None):
    """Cluster rounded (LAT, LON) coordinate pairs into physical moorings.

    Adds df['station_key'] (int mooring id) and df['station_label'] (str) and
    emits the auditable mooring table (id, centroid, rows, WHTH coverage).
    Returns (df, mooring_map) where mooring_map maps rounded (lat, lon) to
    (mooring_id, label) — used by the --station filter in both callers.
    """
    _emit = log._log if log is not None else print

    df = df.copy()
    for c in ("LATITUDE", "LONGITUDE", "DEPTH"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if "DEPTH" not in df.columns:
        _emit("WARNING: 'DEPTH' column missing — using 0.0")
        df["DEPTH"] = 0.0

    lat = df["LATITUDE"].round(MOORING_PREC)
    lon = df["LONGITUDE"].round(MOORING_PREC)
    coord_ok = lat.notna() & lon.notna()
    df["station_key"] = NO_COORD_STATION
    df["station_label"] = NO_COORD_STATION
    mooring_map = {}

    if coord_ok.any():
        pts = df.loc[coord_ok, ["LATITUDE", "LONGITUDE"]].round(MOORING_PREC).drop_duplicates()
        pts_arr = pts.to_numpy()
        ids = fclusterdata(pts_arr, t=MOORING_TOL_DEG, criterion="distance")
        centroids = {}
        point_to_id = {}
        for p, i in zip(pts_arr, ids):
            i = int(i)
            point_to_id[tuple(p)] = i
            centroids.setdefault(i, []).append(p)
        centroids = {i: np.mean(v, axis=0) for i, v in centroids.items()}

        keys = [point_to_id.get((a, b), NO_COORD_STATION) if ok else NO_COORD_STATION
                for a, b, ok in zip(lat, lon, coord_ok)]
        df["station_key"] = keys
        labels = {}
        for i, (clat, clon) in centroids.items():
            labels[i] = f"m{i:02d}_{clat:.3f}_{clon:.3f}"
        df["station_label"] = [labels.get(k, NO_COORD_STATION) for k in keys]
        mooring_map = {p: (i, labels[i]) for p, i in point_to_id.items()}

        _emit(f"Moorings clustered at {MOORING_TOL_DEG} deg: {len(centroids)}")
        for i in sorted(centroids):
            m = df["station_key"] == i
            n_whth = int(df.loc[m, "WHTH"].notna().sum()) if "WHTH" in df.columns else 0
            _emit(f"  {labels[i]:28s} {int(m.sum()):,} rows, {n_whth:,} WHTH-valid")
    else:
        _emit("WARNING: no valid coordinates — treating file as one station")

    return df, mooring_map
