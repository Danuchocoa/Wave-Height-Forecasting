#!/usr/bin/env python3
"""
profiler.py — resource sampling for the reporting system's HPC section.

ProfileRunner wraps a subprocess and samples the whole process tree
(CPU %, RSS, I/O counters) with psutil every `interval` seconds, writing
reports/_experiment/profiler.jsonl. On GPU nodes an optional `nvidia-smi
dmon` sampler runs alongside (guarded — skipped if unavailable).
"""

import json
import shutil
import subprocess
import threading
import time
from pathlib import Path

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False


def _tree_io(proc):
    try:
        io = proc.io_counters()
        return io.read_bytes + io.write_bytes
    except Exception:
        return None


class ProfileRunner:
    def __init__(self, out_path, interval=0.5):
        self.out_path = Path(out_path)
        self.interval = interval
        self._stop = threading.Event()
        self._thread = None

    def _sample(self, proc):
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.out_path, "w", encoding="utf-8") as f:
            while not self._stop.is_set():
                t = time.time()
                try:
                    procs = [proc] + proc.children(recursive=True)
                    cpu = sum(p.cpu_percent(interval=None) for p in procs)
                    rss = sum(p.memory_info().rss for p in procs)
                    io = None
                    for p in procs:
                        v = _tree_io(p)
                        if v is not None:
                            io = (io or 0) + v
                    f.write(json.dumps({"t": round(t, 2), "cpu_pct": round(cpu, 2),
                                        "rss_mb": round(rss / 1e6, 2), "io_bytes": io}) + "\n")
                    f.flush()
                except Exception:
                    pass
                self._stop.wait(self.interval)

    def run(self, cmd, timeout=7200, gpu_log=None):
        if not HAS_PSUTIL:
            subprocess.run(cmd, check=True, timeout=timeout)
            return None

        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True)
        self._thread = threading.Thread(target=self._sample, args=(proc,), daemon=True)
        self._thread.start()

        gpu_proc = None
        if gpu_log and shutil.which("nvidia-smi"):
            gpu_proc = subprocess.Popen(
                ["nvidia-smi", "dmon", "-s", "pucvmet", "-d", "1", "-o", "T"],
                stdout=open(gpu_log, "w"), stderr=subprocess.DEVNULL)

        out, _ = proc.communicate(timeout=timeout)
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        if gpu_proc is not None:
            gpu_proc.terminate()
        if proc.returncode != 0:
            raise RuntimeError(f"profiled command failed (exit {proc.returncode}):\n{out[-2000:]}")
        return out


def load_profile(path):
    if not Path(path).exists():
        return None
    import pandas as pd
    try:
        return pd.read_json(path, lines=True)
    except Exception:
        return None
