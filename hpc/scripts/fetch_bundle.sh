#!/usr/bin/env bash
# fetch_bundle.sh — copy the published HPC data bundle from Bunya into WSL2.
#
# Usage (inside WSL2, one-off):
#   BUNYA_USER=<bunya-login> bash scripts/fetch_bundle.sh
#
# Copies cleaned_data_merged.csv and outputs/runs/_shared/ (data.npz,
# meta_objects.npz, scaler.pkl, feature_cols.json, prep_meta.json) so the
# three new models train on the EXACT published splits (86,275 / 10,658 /
# 10,754 windows; 109,464 samples).
#
# CRITICAL: prepare_data._fresh() compares prep_meta.json's "csv" entry
# (path/size/mtime) against the local CSV. The copied entry holds the Bunya
# path, so an unpatched bundle would be silently regenerated with the v2.3
# pipeline (109,426 / 107,601). This script rewrites that entry and verifies
# the published counts; it exits non-zero on any mismatch.
set -euo pipefail

REMOTE="${BUNYA_USER:?set BUNYA_USER to your Bunya login}@bunya.rcc.uq.edu.au"
SRC="/scratch/user/${BUNYA_USER}/imos_wave"
DST="${HOME}/imos_wave"

mkdir -p "$DST/outputs/runs"

echo "== fetching CSV + shared bundle (this is the exact paper data) =="
rsync -avzP "$REMOTE:$SRC/cleaned_data_merged.csv" "$DST/"
rsync -avzP "$REMOTE:$SRC/outputs/runs/_shared/" "$DST/outputs/runs/_shared/"

echo "== patching prep_meta.json + verifying published counts =="
python3 - "$DST" <<'EOF'
import json, os, sys

dst = sys.argv[1]
csv_path = os.path.join(dst, "cleaned_data_merged.csv")
meta_path = os.path.join(dst, "outputs", "runs", "_shared", "prep_meta.json")

with open(meta_path) as f:
    meta = json.load(f)

meta["csv"] = {
    "path": csv_path,
    "size": os.path.getsize(csv_path),
    "mtime": os.path.getmtime(csv_path),
}
with open(meta_path, "w") as f:
    json.dump(meta, f, indent=2)

expected = {
    "windows_train": 86275, "windows_val": 10658, "windows_test": 10754,
    "n_train": 109464, "n_features": 35,
}
bad = {k: meta.get(k) for k in expected if meta.get(k) != expected[k]}
if bad:
    print("BUNDLE MISMATCH:", bad)
    print("Expected the published v2.1 counts above; got the values shown.")
    print("Fallback: delete _shared/ and let the driver regenerate (v2.3 counts,")
    print("109,426 samples / 107,601 windows) — document this caveat in the report.")
    sys.exit(1)
print("bundle OK: 109,464 samples, windows 86,275/10,658/10,754, 35 features")
EOF

echo "== done: $DST =="
