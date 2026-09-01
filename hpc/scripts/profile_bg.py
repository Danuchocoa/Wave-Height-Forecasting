#!/usr/bin/env python3
"""
profile_bg.py — lightweight background resource sampler for the final slurm
job. Samples CPU %, RSS (process tree of this node's python jobs is
approximated via system-wide metrics) and GPU utilisation into
outputs/profiler.jsonl for the report's HPC section.

Usage (started by run_job.slurm):
    nohup python scripts/profile_bg.py --out outputs/profiler.jsonl --interval 2 &

Stop it by killing the PID (the slurm job does).
"""

import argparse
import json
import subprocess
import time
from pathlib import Path

try:
    import psutil
except ImportError:
    psutil = None


def gpu_stats():
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,power.draw",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5).stdout.strip()
        parts = [p.strip() for p in out.split(",")]
        return {"gpu_pct": float(parts[0]), "gpu_mem_mb": float(parts[1]),
                "gpu_power_w": float(parts[2])}
    except Exception:
        return {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--interval", type=float, default=2.0)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "a", encoding="utf-8") as f:
        while True:
            row = {"t": round(time.time(), 2)}
            if psutil is not None:
                try:
                    row["cpu_pct"] = round(psutil.cpu_percent(interval=None), 1)
                    vm = psutil.virtual_memory()
                    row["rss_mb"] = round((vm.total - vm.available) / 1e6, 1)
                    row["io_bytes"] = None
                except Exception:
                    pass
            row.update(gpu_stats())
            f.write(json.dumps(row) + "\n")
            f.flush()
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
