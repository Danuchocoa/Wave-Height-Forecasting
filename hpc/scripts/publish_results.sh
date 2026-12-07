#!/usr/bin/env bash
# publish_results.sh — export run outputs into the GitHub repo so they can be
# pulled elsewhere for the paper. Run INSIDE WSL after the matrix completes.
# Git add/commit/push happens in PowerShell (credentials live there).
set -euo pipefail

SRC="${HOME}/imos_wave"
REPO="/mnt/c/imos_src/imos-wave-5090-main"
mkdir -p "$REPO/results"

for d in "$SRC"/outputs/runs/*/*; do
    [ -d "$d" ] || continue
    m="$(basename "$(dirname "$d")")"
    h="$(basename "$d")"
    for f in results.json run.json epochs.jsonl test_predictions.csv; do
        if [ -f "$d/$f" ]; then
            cp "$d/$f" "$REPO/results/${m}_${h}_${f}"
        fi
    done
done

if [ -f "$SRC/outputs/runs/all_runs_summary.csv" ]; then
    cp "$SRC/outputs/runs/all_runs_summary.csv" "$REPO/results/all_runs_summary.csv"
fi
if [ -d "$SRC/deliverables" ]; then
    rm -rf "$REPO/results/deliverables"
    cp -r "$SRC/deliverables" "$REPO/results/deliverables"
fi

echo "exported to $REPO/results"
echo "next, in PowerShell:"
echo "  cd C:\\imos_src\\imos-wave-5090-main"
echo "  git add results && git commit -m 'results: local 5090 round' && git push"
