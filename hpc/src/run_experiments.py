#!/usr/bin/env python3
"""
run_experiments.py — multi-model fine-tuning driver.

Reads config/experiments.yaml (18 runs: 6 models x >=3 hyperparameter
configurations, priority-ordered), prepares the shared data bundle ONCE
(cached under outputs/runs/_shared/), pre-downloads all models serially into
the HF cache, then spawns one worker process per GPU. Each worker pulls the
next run from the priority queue and trains it with a RunRecorder
(outputs/runs/{model}/{hp}/).

Requeue-safe: a run is complete only when its run.json status == "completed"
AND results.json exists; the deadline manager skips runs that cannot fit in
the remaining walltime (status skipped_deadline) and workers checkpoint +
exit cleanly when the budget is exhausted between epochs.

Usage:
  python src/run_experiments.py --config config/experiments.yaml \
         [--hf-token TOKEN] [--n-workers N] [--skip-download]
         [--wall-hours H] [--dry-run] [--limit N]
"""
import argparse, json, os, sys, time, glob, subprocess
from dataclasses import dataclass, field, asdict
from typing import Optional

import yaml
import numpy as np

import torch

from run_pipeline import (Logger, load_and_impute, engineer_features,
                          valid_window_starts, build_te_meta, SeqDataset,
                          _feature_cols_sha, SEED, SEQ_LEN, BUFFER)
from training_logger import RunRecorder
from models import get_trainer

# ----------------------------------------------------------------------------
# Specs & data bundle
# ----------------------------------------------------------------------------

@dataclass
class RunSpec:
    id: str
    model_key: str
    hp_key: str
    model_id: str
    family: str
    priority: int
    lr: float = 1e-4
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.1
    lora: bool = True
    batch_size: int = 32
    epochs_max: int = 10
    epochs_min: int = 3
    weight_decay: float = 1e-3
    hidden: int = 0
    step_log_every: int = 10
    early_stop_patience: int = 4
    grad_clip: float = 1.0
    deadline_fn: Optional[object] = None   # set by the worker (not serialized)

    def resolve(self, g: dict):
        self.early_stop_patience = g.get("early_stop_patience", self.early_stop_patience)
        self.grad_clip = g.get("grad_clip", self.grad_clip)
        self.step_log_every = self.step_log_every or g.get("step_log_every", 10)
        return self

    def to_cfg(self, g: dict):
        return {
            "id": self.id, "model_key": self.model_key, "hp_key": self.hp_key,
            "model_id": self.model_id, "family": self.family, "priority": self.priority,
            "lr": self.lr, "lora_r": self.lora_r, "lora_alpha": self.lora_alpha,
            "lora_dropout": self.lora_dropout, "lora": self.lora,
            "batch_size": self.batch_size,
            "epochs_max": self.epochs_max, "epochs_min": self.epochs_min,
            "weight_decay": self.weight_decay, "hidden": self.hidden,
            "step_log_every": self.step_log_every,
            "early_stop_patience": self.early_stop_patience,
            "grad_clip": self.grad_clip,
            "scheduler": "cosine", "loss": g.get("loss", "mse"),
            "split": g["split"], "buffer": g["buffer"], "seq_len": g["seq_len"],
            "patch_size": g["patch_size"], "seed": g["seed"],
        }


@dataclass
class DataBundle:
    X_train_s: np.ndarray; y_train: np.ndarray
    X_val_s: np.ndarray; y_val: np.ndarray
    X_test_s: np.ndarray; y_test: np.ndarray
    tr_starts: np.ndarray; va_starts: np.ndarray; te_starts: np.ndarray
    te_meta_win: dict; val_meta: dict
    whth_train: np.ndarray; whth_val: np.ndarray; whth_test: np.ndarray
    feat_cols: list; n_feat: int
    counts: dict


def load_experiments(path, log):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    g = cfg["global"]
    specs = []
    for r in cfg["runs"]:
        spec = RunSpec(**r).resolve(g)
        specs.append(spec)
    specs.sort(key=lambda s: s.priority)
    log._log(f"Experiment matrix: {len(specs)} runs, "
             f"{len(set(s.model_key for s in specs))} models, priorities "
             f"{specs[0].priority}..{specs[-1].priority}")
    return cfg, specs


# ----------------------------------------------------------------------------
# Shared data prep (cached)
# ----------------------------------------------------------------------------

def prepare_data(cfg, log):
    g = cfg["global"]
    out_root = os.path.expandvars(g["outputs_root"])
    shared = os.path.join(out_root, "_shared")
    os.makedirs(shared, exist_ok=True)
    meta_path = os.path.join(shared, "prep_meta.json")
    data_path = os.path.join(shared, "data.npz")
    csv_path = os.path.expandvars(g["input_csv"])
    csv_stat = {"path": csv_path,
                "size": os.path.getsize(csv_path),
                "mtime": os.path.getmtime(csv_path)}

    def _fresh():
        if not os.path.exists(meta_path) or not os.path.exists(data_path):
            return True
        with open(meta_path) as f:
            meta = json.load(f)
        return meta.get("csv") != csv_stat

    if _fresh():
        log._log("Preparing shared data bundle (first time / changed input)...")
        df, load_stats = load_and_impute(csv_path, log)
        feats_df, feat_cols, whth_ref, blocks = engineer_features(df, log)
        N = len(feats_df)
        split_f = g["split"]
        buffer = int(g["buffer"])
        s80, s90 = int(split_f[0]*N), int((split_f[0]+split_f[1])*N)

        X_all = feats_df[feat_cols].values.astype(np.float32)
        y_all = feats_df["WHTH_target"].values.astype(np.float32)
        from sklearn.preprocessing import StandardScaler
        import joblib
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_all[:s80])
        X_val_s = scaler.transform(X_all[s80+buffer:s90])
        X_test_s = scaler.transform(X_all[s90+buffer:])
        y_train, y_val, y_test = y_all[:s80], y_all[s80+buffer:s90], y_all[s90+buffer:]

        tr_starts = valid_window_starts(blocks, 0, s80, feats_df.index)
        va_starts = valid_window_starts(blocks, s80+buffer, s90, feats_df.index) - (s80+buffer)
        te_starts_g = valid_window_starts(blocks, s90+buffer, N, feats_df.index)
        te_starts = te_starts_g - (s90+buffer)
        assert len(tr_starts) and len(va_starts) and len(te_starts), "empty split windows"
        log._log(f"Windows: train={len(tr_starts):,} val={len(va_starts):,} "
                 f"test={len(te_starts):,}")

        va_starts_g = va_starts + (s80+buffer)
        te_meta_win = build_te_meta(feats_df, whth_ref, te_starts_g + SEQ_LEN - 1,
                                    te_starts_g + SEQ_LEN)
        val_meta = build_te_meta(feats_df, whth_ref, va_starts_g + SEQ_LEN - 1,
                                 va_starts_g + SEQ_LEN)
        whth_arr = whth_ref.to_numpy(dtype=np.float32)

        np.savez(data_path,
                 X_train_s=X_train_s, X_val_s=X_val_s, X_test_s=X_test_s,
                 y_train=y_train, y_val=y_val, y_test=y_test,
                 tr_starts=tr_starts, va_starts=va_starts, te_starts=te_starts,
                 whth_train=whth_arr[:s80],
                 whth_val=whth_arr[s80+buffer:s90],
                 whth_test=whth_arr[s90+buffer:],
                 te_wppe=te_meta_win["wppe"], te_depth=te_meta_win["depth"],
                 te_whth_current=te_meta_win["whth_current"],
                 va_wppe=val_meta["wppe"], va_depth=val_meta["depth"],
                 va_whth_current=val_meta["whth_current"])
        np.savez(os.path.join(shared, "meta_objects.npz"),
                 te_station=np.asarray(te_meta_win["station"], dtype=object),
                 te_time=np.asarray([str(t) for t in te_meta_win["time"]], dtype=object),
                 va_station=np.asarray(val_meta["station"], dtype=object),
                 va_time=np.asarray([str(t) for t in val_meta["time"]], dtype=object),
                 allow_pickle=True)
        joblib.dump(scaler, os.path.join(shared, "scaler.pkl"))
        with open(os.path.join(shared, "feature_cols.json"), "w") as f:
            json.dump(feat_cols, f)
        with open(meta_path, "w") as f:
            json.dump({"csv": csv_stat, "feature_cols_sha": _feature_cols_sha(feat_cols),
                       "n_features": len(feat_cols), "n_train": int(len(X_train_s)),
                       "n_val": int(len(X_val_s)), "n_test": int(len(X_test_s)),
                       "windows_train": int(len(tr_starts)),
                       "windows_val": int(len(va_starts)),
                       "windows_test": int(len(te_starts)),
                       "n_imputed": int(load_stats["n_imputed"]),
                       "n_qc_dropped": int(load_stats["n_qc_dropped"]),
                       "split": list(split_f), "buffer": buffer}, f)
        log._log(f"Shared bundle cached in {shared}")
    else:
        log._log(f"Shared bundle cache HIT ({shared})")

    return shared


def load_data_bundle(shared, log):
    z = np.load(os.path.join(shared, "data.npz"), mmap_mode="r")
    mo = np.load(os.path.join(shared, "meta_objects.npz"), allow_pickle=True)
    with open(os.path.join(shared, "prep_meta.json")) as f:
        meta = json.load(f)
    with open(os.path.join(shared, "feature_cols.json")) as f:
        feat_cols = json.load(f)
    te_meta_win = {"wppe": z["te_wppe"], "depth": z["te_depth"],
                   "whth_current": z["te_whth_current"],
                   "station": mo["te_station"], "time": mo["te_time"]}
    val_meta = {"wppe": z["va_wppe"], "depth": z["va_depth"],
                "whth_current": z["va_whth_current"],
                "station": mo["va_station"], "time": mo["va_time"]}
    return DataBundle(
        X_train_s=z["X_train_s"], y_train=z["y_train"],
        X_val_s=z["X_val_s"], y_val=z["y_val"],
        X_test_s=z["X_test_s"], y_test=z["y_test"],
        tr_starts=z["tr_starts"], va_starts=z["va_starts"], te_starts=z["te_starts"],
        te_meta_win=te_meta_win, val_meta=val_meta,
        whth_train=z["whth_train"], whth_val=z["whth_val"], whth_test=z["whth_test"],
        feat_cols=feat_cols, n_feat=meta["n_features"], counts=meta)


# ----------------------------------------------------------------------------
# Model pre-download (serial; HF cache race avoided)
# ----------------------------------------------------------------------------

def pre_download(cfg, specs, log, skip=False):
    if skip:
        log._log("Model pre-download SKIPPED (cache assumed warm)")
        return
    from huggingface_hub import snapshot_download
    seen = set()
    for s in specs:
        if s.model_id in seen:
            continue
        seen.add(s.model_id)
        t0 = time.time()
        try:
            path = snapshot_download(s.model_id, token=True)
            log._log(f"Downloaded {s.model_id} -> {path} [{time.time()-t0:.0f}s]")
        except Exception as e:
            log._log(f"WARNING: download failed for {s.model_id}: {type(e).__name__}: {e}")


# ----------------------------------------------------------------------------
# Deadline management
# ----------------------------------------------------------------------------

class DeadlineManager:
    def __init__(self, cfg):
        g = cfg["global"]
        self.wall_hours = float(os.environ.get("RUN_WALL_HOURS") or g.get("wall_hours", 96))
        start = os.environ.get("RUN_WALL_START")
        if start:
            self.start_ts = float(start)
        else:
            try:
                out = subprocess.check_output(
                    ["scontrol", "show", "job", os.environ["SLURM_JOB_ID"]],
                    stderr=subprocess.DEVNULL, text=True)
                for line in out.splitlines():
                    if "StartTime=" in line:
                        from datetime import datetime
                        self.start_ts = datetime.strptime(
                            line.split("StartTime=")[1].split()[0],
                            "%Y-%m-%dT%H:%M:%S").timestamp()
                        break
                else:
                    self.start_ts = time.time()
            except Exception:
                self.start_ts = time.time()
        self.deadline_ts = self.start_ts + self.wall_hours * 3600
        self.safety = float(g.get("deadline_safety", 0.85))
        self.epoch_priors_s = {k: float(v) for k, v in g.get("epoch_cost_est_s", {}).items()}

    def remaining(self):
        return max(0.0, self.deadline_ts - time.time())

    def _family_ema(self, family, out_root):
        """Mean epoch duration across the same family's epochs.jsonl files."""
        durs = []
        for p in glob.glob(os.path.join(out_root, "*", "*", "epochs.jsonl")):
            if family not in p:
                continue
            try:
                for line in open(p):
                    row = json.loads(line)
                    if "epoch_duration_s" in row:
                        durs.append(float(row["epoch_duration_s"]))
            except Exception:
                pass
        return float(np.mean(durs)) if durs else None

    def eta(self, spec, out_root, epochs_done=0):
        ema = self._family_ema(spec.model_key, out_root)
        per_epoch = ema if ema else self.epoch_priors_s.get(spec.model_key, 3600)
        remaining_ep = max(0, spec.epochs_min - epochs_done)
        return per_epoch * remaining_ep * 1.15  # + val/test overhead

    def can_fit(self, spec, out_root, epochs_done=0):
        return self.eta(spec, out_root, epochs_done) <= self.safety * self.remaining()


# ----------------------------------------------------------------------------
# Workers
# ----------------------------------------------------------------------------

def _run_status(run_dir):
    try:
        with open(os.path.join(run_dir, "run.json")) as f:
            return json.load(f).get("status")
    except Exception:
        return None


def worker_main(rank, queue, cfg, specs_dict, shared, wall_params, log_path):
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    seed = cfg["global"]["seed"] + 1000 * rank
    torch.manual_seed(seed)
    np.random.seed(seed)
    import random
    random.seed(seed)

    log = Logger(log_path)
    dm = DeadlineManager.__new__(DeadlineManager)
    dm.wall_hours = wall_params["hours"]
    dm.start_ts = wall_params["start"]
    dm.deadline_ts = dm.start_ts + dm.wall_hours * 3600
    dm.safety = cfg["global"].get("deadline_safety", 0.85)
    dm.epoch_priors_s = {k: float(v) for k, v in cfg["global"].get("epoch_cost_est_s", {}).items()}

    bundle = load_data_bundle(shared, log)
    out_root = os.path.expandvars(cfg["global"]["outputs_root"])
    g = cfg["global"]

    while True:
        try:
            idx = queue.get(timeout=1)
        except Exception:
            return
        spec = RunSpec(**specs_dict[idx]).resolve(g)
        run_dir = os.path.join(out_root, spec.model_key, spec.hp_key)
        recorder = RunRecorder(run_dir, spec.id, log, checkpoint_keep=g.get("checkpoint_keep", 2))
        if _run_status(run_dir) == "completed" and os.path.exists(
                os.path.join(run_dir, "results.json")):
            log._log(f"{spec.id}: already completed — skipping")
            recorder._index_row({"model_key": spec.model_key, "hp_key": spec.hp_key,
                                 "priority": spec.priority, "model_id": spec.model_id,
                                 "status": "skipped_completed", "epochs_done": 0,
                                 "epochs_max": spec.epochs_max, "best_val_rmse": None,
                                 "test_rmse": None, "test_r2": None,
                                 "wall_hours": None, "gpu_id": rank,
                                 "node": os.uname().nodename if hasattr(os, "uname") else "",
                                 "path": run_dir})
            continue
        if not dm.can_fit(spec, out_root):
            log._log(f"{spec.id}: eta > {dm.safety*100:.0f}% of remaining walltime — "
                     f"skipping (re-eligible on requeue)")
            recorder._index_row({"model_key": spec.model_key, "hp_key": spec.hp_key,
                                 "priority": spec.priority, "model_id": spec.model_id,
                                 "status": "skipped_deadline", "epochs_done": 0,
                                 "epochs_max": spec.epochs_max, "best_val_rmse": None,
                                 "test_rmse": None, "test_r2": None,
                                 "wall_hours": None, "gpu_id": rank,
                                 "node": "", "path": run_dir})
            continue

        spec.deadline_fn = lambda: dm.remaining() <= 300  # 5-min safety margin
        log._log(f"=== Starting {spec.id} (priority {spec.priority}, "
                 f"{spec.model_id}, lr={spec.lr}, r={spec.lora_r}, bs={spec.batch_size}, "
                 f"epochs {spec.epochs_min}-{spec.epochs_max}) on GPU {rank} ===")
        t0 = time.time()
        try:
            recorder.start(spec.to_cfg(g), device_index=rank)
            recorder.update({"gpu_id": rank,
                             "node": os.uname().nodename if hasattr(os, "uname") else "",
                             "wall_hours": None, "torch_version": torch.__version__,
                             "cuda_version": torch.version.cuda})
            trainer = get_trainer(spec.family)
            results = trainer(spec, bundle, device, recorder, log,
                              hf_token=os.environ.get("HF_TOKEN"))
            recorder.update({"wall_hours": round((time.time() - t0) / 3600, 3)})
            if results is not None:
                results["config"] = spec.to_cfg(g)
                recorder.finish(results)
                log._log(f"=== {spec.id} DONE: RMSE={results.get('rmse'):.4f} "
                         f"R2={results.get('r2'):.4f} [{recorder.log.elapsed()}] ===")
        except Exception as e:
            recorder.abort(f"worker crash: {type(e).__name__}: {e}")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def write_summary(out_root, log):
    rows = {}
    index_path = os.path.join(out_root, "index.jsonl")
    if not os.path.exists(index_path):
        return
    for line in open(index_path):
        try:
            r = json.loads(line)
        except Exception:
            continue
        rows[r["run_id"]] = r  # latest row per run wins
    import csv
    tmp = os.path.join(out_root, "all_runs_summary.csv.tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "hp", "model_id", "priority", "status", "lr", "epochs_done",
                    "epochs_max", "best_val_rmse", "test_rmse", "test_r2", "wall_hours",
                    "gpu_id", "node"])
        for r in sorted(rows.values(), key=lambda r: r.get("priority") or 0):
            run_dir = r["path"]
            lr = ""
            try:
                with open(os.path.join(run_dir, "run.json")) as f:
                    lr = json.load(f).get("lr", "")
            except Exception:
                pass
            w.writerow([r.get("model"), r.get("hp"), r.get("model_id"),
                        r.get("priority"), r.get("status"), lr, r.get("epochs_done"),
                        r.get("epochs_max"), r.get("best_val_rmse"), r.get("test_rmse"),
                        r.get("test_r2"), r.get("wall_hours"), r.get("gpu_id"),
                        r.get("node")])
    os.replace(tmp, os.path.join(out_root, "all_runs_summary.csv"))
    log._log(f"Leaderboard: {os.path.join(out_root, 'all_runs_summary.csv')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--hf-token", default=None)
    ap.add_argument("--n-workers", type=int, default=None)
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--wall-hours", type=float, default=None)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    cfg, specs = load_experiments(args.config, Logger(None))
    if args.hf_token:
        os.environ["HF_TOKEN"] = args.hf_token
    g = cfg["global"]
    out_root = os.path.expandvars(g["outputs_root"])
    os.makedirs(out_root, exist_ok=True)
    LOG = Logger(os.path.join(out_root, "driver.log"))

    if args.dry_run:
        for s in specs:
            LOG._log(f"[dry-run] {s.priority:2d} {s.id:22s} {s.model_id:45s} "
                     f"lr={s.lr:g} r={s.lora_r} bs={s.batch_size} "
                     f"ep {s.epochs_min}-{s.epochs_max}")
        return

    shared = prepare_data(cfg, LOG)
    pre_download(cfg, specs, LOG, skip=args.skip_download)

    n_gpu = torch.cuda.device_count()
    n_workers = args.n_workers or min(n_gpu, len(specs)) or 1
    LOG._log(f"GPUs: {n_gpu} | workers: {n_workers}")

    wall_start = float(os.environ.get("RUN_WALL_START") or time.time())
    wall_hours = args.wall_hours or float(os.environ.get("RUN_WALL_HOURS") or g.get("wall_hours", 96))
    wall_params = {"start": wall_start, "hours": wall_hours}

    import torch.multiprocessing as mp
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    specs_dict = [asdict(s) for s in specs]
    for s in specs_dict:
        s.pop("deadline_fn", None)
    idxs = list(range(len(specs)))[:args.limit] if args.limit else list(range(len(specs)))
    for i in idxs:
        queue.put(i)

    procs = [ctx.Process(target=worker_main,
                         args=(rank, queue, cfg, specs_dict, shared, wall_params,
                               os.path.join(out_root, f"driver_worker{rank}.log")))
             for rank in range(n_workers)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()

    write_summary(out_root, LOG)
    completed = sum(1 for s in specs
                    if _run_status(os.path.join(out_root, s.model_key, s.hp_key)) == "completed")
    LOG._log(f"EXPERIMENTS DONE: {completed}/{len(specs)} runs completed "
             f"(summary: {os.path.join(out_root, 'all_runs_summary.csv')})")


if __name__ == "__main__":
    main()
