#!/usr/bin/env python3
"""
training_logger.py — Lossless real-time training persistence.

Everything is written to disk the moment it exists — nothing lives only in
memory. One run directory per (model, hyperparameters) combination:

    outputs/runs/{model}/{hp}/
        run.json                  config, seeds, dataset info, model info, status
        epochs.jsonl              1 line per epoch (loss, metrics, lr, grad stats, GPU)
        steps.jsonl               1 line per step/batch (loss, grad norm, lr, throughput)
        system.jsonl              GPU/CPU/RAM samples every ~5 s (sampler thread)
        predictions_epoch_{e}.csv val predictions + targets + physics violations
        test_predictions.csv      test predictions + targets (final)
        checkpoints/epoch_{e}.pt  model+optimizer+scheduler+rng states (atomic)
        checkpoints/best.pt       best validation checkpoint
        errors.log                warnings/errors
        results.json              paper contract: rmse/r2/per_station/config

Aggregated (shared, flock-guarded): outputs/runs/index.jsonl +
outputs/runs/all_runs_summary.csv — rebuilt atomically on every completion.

This maps 1:1 to the 21 persistence categories required for downstream
graphs/analyses; the reporting stack can be refactored mechanically from
these files without rerunning training.
"""
import json, os, sys, time, threading, csv, random
from datetime import datetime

import numpy as np
import torch

try:
    import fcntl
    def _lock(fh):
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
    def _unlock(fh):
        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
except ImportError:  # Windows (local tests): no advisory locks
    def _lock(fh):
        pass
    def _unlock(fh):
        pass

try:
    import psutil
except ImportError:
    psutil = None


def _now():
    return datetime.now().isoformat(timespec="seconds")


def _write_json_atomic(obj, path):
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def _append_jsonl(path, obj):
    with open(path, "a") as f:
        f.write(json.dumps(obj) + "\n")
        f.flush()


class SystemSampler(threading.Thread):
    """Background sampler: GPU utilisation/memory, CPU %, RSS/VMS.

    Appends one JSON line to system.jsonl every `interval_s` seconds.
    pynvml is used when importable (Bunya has nvidia drivers); otherwise
    psutil-only metrics are recorded and a one-time warning is logged."""

    def __init__(self, path, log, interval_s=5.0, device_index=0):
        super().__init__(daemon=True)
        self.path = path
        self.log = log
        self.interval_s = interval_s
        self.device_index = device_index
        self._stop = threading.Event()
        self._nvml = None
        self._handle = None
        try:
            import pynvml
            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
        except Exception:
            # Only warn when a GPU is actually present but NVML is broken.
            # Login/test nodes have no CUDA - CPU/RAM-only sampling is
            # expected there and stays quiet.
            try:
                import torch
                cuda_ok = bool(torch.cuda.is_available())
            except Exception:
                cuda_ok = False
            if cuda_ok:
                self.log.warn("SystemSampler: pynvml unavailable but CUDA is present - "
                              "GPU metrics will be 0; CPU/RAM via psutil only")

    def stop(self):
        self._stop.set()

    def run(self):
        proc = psutil.Process(os.getpid()) if psutil else None
        while not self._stop.is_set():
            row = {
                "wall_ts": _now(),
                "gpu_util_pct": 0.0,
                "gpu_mem_used_mb": 0.0,
                "gpu_mem_total_mb": 0.0,
                "cpu_pct": float(proc.cpu_percent(interval=None)) if proc else 0.0,
                "rss_mb": float(proc.memory_info().rss) / 1e6 if proc else 0.0,
                "vms_mb": float(proc.memory_info().vms) / 1e6 if proc else 0.0,
            }
            if self._nvml is not None:
                try:
                    util = self._nvml.nvmlDeviceGetUtilizationRates(self._handle)
                    mem = self._nvml.nvmlDeviceGetMemoryInfo(self._handle)
                    row["gpu_util_pct"] = float(util.gpu)
                    row["gpu_mem_used_mb"] = float(mem.used) / 1e6
                    row["gpu_mem_total_mb"] = float(mem.total) / 1e6
                except Exception:
                    pass
            _append_jsonl(self.path, row)
            self._stop.wait(self.interval_s)


class RunRecorder:
    """All persistence for one (model, hyperparameters) run."""

    def __init__(self, run_dir, run_id, log, checkpoint_keep=2):
        self.run_dir = run_dir
        self.run_id = run_id
        self.log = log
        self.checkpoint_keep = int(checkpoint_keep)
        self.ckpt_dir = os.path.join(run_dir, "checkpoints")
        os.makedirs(self.ckpt_dir, exist_ok=True)
        self.run_json = os.path.join(run_dir, "run.json")
        self.epochs_jsonl = os.path.join(run_dir, "epochs.jsonl")
        self.steps_jsonl = os.path.join(run_dir, "steps.jsonl")
        self.system_jsonl = os.path.join(run_dir, "system.jsonl")
        self.errors_log = os.path.join(run_dir, "errors.log")
        if not os.path.exists(self.errors_log):
            open(self.errors_log, "w").close()
        self.results_json = os.path.join(run_dir, "results.json")
        # Shared index lives in the runs root (outputs/runs/index.jsonl in the
        # real driver). Walk up until a directory named "runs" is found; for
        # ad-hoc callers (tests with a bare temp dir) index writing is
        # disabled rather than landing on a wrong path like "/index.jsonl".
        idx_root = None
        p = os.path.abspath(run_dir)
        while True:
            parent = os.path.dirname(p)
            if parent == p:
                break
            if os.path.basename(parent) == "runs":
                idx_root = parent
                break
            p = parent
        self.index_path = os.path.join(idx_root, "index.jsonl") if idx_root else None
        if self.index_path is None:
            log.warn(f"index disabled: no 'runs' directory in path {run_dir}")
        self._sampler = None
        self._cfg = {}

    # ------------------------------------------------------------ lifecycle
    def start(self, cfg, device_index=0):
        """Write run.json with status=running; spawn the system sampler."""
        self._cfg = dict(cfg)
        obj = dict(self._cfg)
        obj.update({
            "run_id": self.run_id,
            "status": "running",
            "wall_start": _now(),
            "wall_end": None,
            "n_resumes": 0,
            "exit_reason": None,
            "path": self.run_dir,
        })
        _write_json_atomic(obj, self.run_json)
        self._sampler = SystemSampler(self.system_jsonl, self.log,
                                      device_index=device_index)
        self._sampler.start()
        self._index_row(obj)

    def update(self, kwargs):
        """Merge fields into run.json (atomic)."""
        try:
            with open(self.run_json) as f:
                obj = json.load(f)
        except Exception:
            obj = dict(self._cfg)
        obj.update(kwargs)
        _write_json_atomic(obj, self.run_json)

    def resume_state(self):
        """Latest checkpoint path + epoch + best_val, or None."""
        try:
            with open(self.run_json) as f:
                obj = json.load(f)
        except Exception:
            return None
        latest, best_ep, best_val = None, None, None
        epochs = [int(f.split("_")[1].split(".")[0])
                  for f in os.listdir(self.ckpt_dir)
                  if f.startswith("epoch_") and f.endswith(".pt")]
        if epochs:
            latest = os.path.join(self.ckpt_dir, f"epoch_{max(epochs)}.pt")
        best_path = os.path.join(self.ckpt_dir, "best.pt")
        if os.path.exists(best_path):
            best_val = obj.get("best_val")
        return {"latest_ckpt": latest, "best_val": best_val, "run_json": obj}

    def finish(self, results):
        """Completed: results.json + run.json status=completed + index row."""
        _write_json_atomic(results, self.results_json)
        self.update({"status": "completed", "wall_end": _now(),
                     "exit_reason": "completed",
                     "best_val_rmse": results.get("val_rmse_best"),
                     "test_rmse": results.get("rmse"),
                     "test_r2": results.get("r2")})
        self._index_row(self._read_run_json())
        if self._sampler:
            self._sampler.stop()

    def abort(self, msg, status="failed"):
        """Failure/deadline-skip: run.json status + errors.log + index row."""
        self.error(msg)
        self.update({"status": status, "wall_end": _now(), "exit_reason": msg[:400]})
        self._index_row(self._read_run_json())
        if self._sampler:
            self._sampler.stop()

    def _read_run_json(self):
        try:
            with open(self.run_json) as f:
                return json.load(f)
        except Exception:
            return dict(self._cfg)

    def _index_row(self, obj):
        row = {
            "run_id": self.run_id,
            "model": obj.get("model_key"),
            "hp": obj.get("hp_key"),
            "priority": obj.get("priority"),
            "model_id": obj.get("model_id"),
            "status": obj.get("status"),
            "epochs_done": obj.get("epochs_done", 0),
            "epochs_max": obj.get("epochs_max"),
            "best_val_rmse": obj.get("best_val_rmse"),
            "test_rmse": obj.get("test_rmse"),
            "test_r2": obj.get("test_r2"),
            "wall_hours": obj.get("wall_hours"),
            "gpu_id": obj.get("gpu_id"),
            "node": obj.get("node"),
            "path": self.run_dir,
            "updated_at": _now(),
        }
        if not self.index_path:
            return
        try:
            os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
            with open(self.index_path, "a") as f:
                _lock(f)
                f.write(json.dumps(row) + "\n")
                f.flush()
                _unlock(f)
        except Exception as e:  # never let bookkeeping kill training
            self.log.warn(f"index row write failed: {e}")

    # ------------------------------------------------------------ data sinks
    def log_step(self, epoch, step, metrics):
        row = {"wall_ts": _now(), "epoch": int(epoch), "step": int(step)}
        row.update({k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                    for k, v in metrics.items()})
        _append_jsonl(self.steps_jsonl, row)

    def log_epoch(self, epoch, metrics):
        row = {"wall_ts": _now(), "epoch": int(epoch)}
        row.update(metrics)
        _append_jsonl(self.epochs_jsonl, row)

    def save_predictions(self, split, epoch, times, stations, preds_raw,
                         preds_corr, targets, n_violations):
        if split == "test":
            path = os.path.join(self.run_dir, "test_predictions.csv")
        else:
            path = os.path.join(self.run_dir, f"predictions_epoch_{int(epoch)}.csv")
        tmp = f"{path}.tmp"
        with open(tmp, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["TIME", "station", "WHTH_pred_raw", "WHTH_pred_corrected",
                        "n_violations", "WHTH_actual"])
            for i in range(len(preds_raw)):
                w.writerow([times[i], stations[i], f"{preds_raw[i]:.6f}",
                            f"{preds_corr[i]:.6f}", int(n_violations[i]),
                            f"{targets[i]:.6f}"])
        os.replace(tmp, path)

    def save_checkpoint(self, epoch, state, is_best=False):
        from run_pipeline import _atomic_save
        path = os.path.join(self.ckpt_dir, f"epoch_{int(epoch)}.pt")
        _atomic_save(state, path)
        if is_best:
            _atomic_save(state, os.path.join(self.ckpt_dir, "best.pt"))
        # prune: keep last checkpoint_keep epoch files (+ best.pt)
        kept = sorted([int(f.split("_")[1].split(".")[0])
                       for f in os.listdir(self.ckpt_dir)
                       if f.startswith("epoch_") and f.endswith(".pt")])
        for old in kept[:-self.checkpoint_keep]:
            try:
                os.remove(os.path.join(self.ckpt_dir, f"epoch_{old}.pt"))
            except OSError:
                pass

    def error(self, msg):
        with open(self.errors_log, "a") as f:
            f.write(f"[{_now()}] {msg}\n")
            f.flush()
        self.log.error(msg)

    def warn(self, msg):
        with open(self.errors_log, "a") as f:
            f.write(f"[{_now()}] WARNING: {msg}\n")
            f.flush()
        self.log.warn(msg)


class DeadlineReached(Exception):
    """Raised between epochs when the walltime budget is exhausted."""


def grad_stats(model, grad_norm=None):
    """Mean/max of the (clipped) gradient norm is caller-supplied per step via
    clip_grad_norm_ return; here we also accumulate the raw per-parameter
    max abs grad as a diagnostic."""
    mx = 0.0
    for p in model.parameters():
        if p.grad is not None:
            g = p.grad.detach().abs()
            if g.numel():
                mx = max(mx, float(g.max()))
    return {"grad_param_abs_max": mx}



def _trainable_state(model):
    """Trainable-only state dict (bitsandbytes-safe checkpoints).

    state_dict() returns detached tensors (requires_grad=False), so trainable
    weights must be selected by NAME from named_parameters()."""
    names = {n for n, p in model.named_parameters() if p.requires_grad}
    return {n: v for n, v in model.state_dict().items() if n in names}

class TrainSession:
    """Model-agnostic epoch loop shared by the decoder-LLM and patch-model
    families (standard (B,48,35) -> scalar MSE path).

    Persists: per-step loss/grad-norm/lr/throughput (steps.jsonl), per-epoch
    loss/components/metrics/GPU/duration (epochs.jsonl), val predictions per
    epoch, atomic checkpoints (last-N + best), early stopping after
    epochs_min, cosine schedule state, and clean DeadlineReached exits.
    """

    def __init__(self, recorder, log, device, deadline_fn=None, deadline_check=True):
        self.recorder = recorder
        self.log = log
        self.device = device
        self.deadline_fn = deadline_fn or (lambda: False)
        self.deadline_check = deadline_check

    def run(self, model, train_loader, val_loader, optimizer, scheduler, crit,
            epochs_max, epochs_min, patience, grad_clip, step_log_every=10,
            state_fn=None, val_fn=None, epochs_done=0, best_val=float("inf"),
            model_name="model"):
        """state_fn(model) -> state_dict subset for checkpoints (default: full
        trainable-only). val_fn(model, loader) -> (loss, loss_components,
        predictions, targets) for the val split; default is MSE mean loss."""
        from run_pipeline import clear_memory, CURRENT_FEATURE_COLS_SHA
        from sklearn.metrics import mean_squared_error, r2_score
        import math

        if state_fn is None:
            state_fn = _trainable_state

        def _default_val(model, loader):
            model.eval()
            tot, n = 0.0, 0
            preds, acts = [], []
            with torch.no_grad():
                for x, y in loader:
                    x, y = x.to(self.device), y.to(self.device)
                    out = model(x)
                    tot += crit(out, y).item() * len(y)
                    n += len(y)
                    preds.extend(out.cpu().numpy().tolist())
                    acts.extend(y.cpu().numpy().tolist())
            return tot / max(1, n), {"mse": tot / max(1, n)}, \
                np.asarray(preds), np.asarray(acts)

        val_fn = val_fn or _default_val
        epochs_run = []
        for ep in range(epochs_done, epochs_max):
            if self.deadline_check and self.deadline_fn():
                # clean exit: checkpoint + status=interrupted
                try:
                    self.recorder.save_checkpoint(ep - 1 if ep > epochs_done else epochs_done - 1,
                                                  self._ckpt_state(model, optimizer, scheduler,
                                                                   ep - 1, best_val))
                except Exception:
                    pass
                raise DeadlineReached(f"walltime budget exhausted before epoch {ep}")

            ep_t0 = time.time()
            model.train()
            tr_loss, tr_n = 0.0, 0
            gnorm_accum = []
            lr_now = float(optimizer.param_groups[0]["lr"])
            samples = 0
            for bi, (x, y) in enumerate(train_loader):
                x, y = x.to(self.device), y.to(self.device)
                optimizer.zero_grad()
                loss = crit(model(x), y)
                loss.backward()
                if grad_clip:
                    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                else:
                    gn = float("nan")
                optimizer.step()
                tr_loss += loss.item() * len(y)
                tr_n += len(y)
                samples += len(y)
                gnorm_accum.append(float(gn) if gn == gn else 0.0)
                if step_log_every and (bi % step_log_every == 0 or bi == len(train_loader) - 1):
                    self.recorder.log_step(ep, bi, {
                        "loss": float(loss.item()),
                        "grad_norm": float(gn) if gn == gn else None,
                        "lr": lr_now,
                        "samples_per_sec": float(samples / max(1e-6, time.time() - ep_t0)),
                        "gpu_util_pct": self._gpu_util(),
                        "gpu_mem_mb": self._gpu_mem(),
                        "step_samples": int(samples),
                    })
            tr_loss /= max(1, tr_n)
            gmean = float(np.mean(gnorm_accum)) if gnorm_accum else 0.0
            gmax = float(np.max(gnorm_accum)) if gnorm_accum else 0.0

            v_loss, v_components, v_preds, v_acts = val_fn(model, val_loader)
            scheduler.step()

            improved = v_loss < best_val
            if improved:
                best_val = v_loss
                pat = 0
            else:
                pat = getattr(self, "_pat", 0) + 1
            self._pat = pat

            is_best = improved
            self.recorder.save_checkpoint(ep, self._ckpt_state(
                model, optimizer, scheduler, ep, best_val), is_best=is_best)
            self.recorder.save_predictions(
                "val", ep,
                self._val_times[:len(v_preds)], self._val_stations[:len(v_preds)],
                v_preds, v_preds, v_acts, np.zeros(len(v_preds), dtype=int))

            ep_dt = time.time() - ep_t0
            self.recorder.log_epoch(ep, {
                "wall_epoch_start": datetime.fromtimestamp(ep_t0).isoformat(timespec="seconds"),
                "wall_epoch_end": _now(),
                "epoch_duration_s": round(ep_dt, 2),
                "train_loss": float(tr_loss),
                "val_loss": float(v_loss),
                "loss_components": v_components,
                "lr": lr_now,
                "grad_norm_mean": round(gmean, 6),
                "grad_norm_max": round(gmax, 6),
                "is_best": is_best,
                "best_val_loss": float(best_val),
                "early_stop_patience": patience,
                "samples_seen": int(samples),
                "throughput_samples_s": float(samples / max(1e-6, ep_dt)),
                "gpu_util_pct": self._gpu_util(),
                "gpu_mem_mb": self._gpu_mem(),
                "batches_per_epoch": int(len(train_loader)),
            })
            self.recorder.update({"epochs_done": ep + 1, "best_val": float(best_val),
                                  "best_val_rmse": float(math.sqrt(best_val)) if best_val < float("inf") else None})
            self.log._log(f"{model_name} Ep {ep+1:3d}/{epochs_max} Tr {tr_loss:.6f} "
                          f"Val {v_loss:.6f} RMSE {math.sqrt(v_loss):.4f} lr {lr_now:.2e} "
                          f"{'*BEST*' if improved else ''} [{ep_dt:.0f}s]")
            epochs_run.append(ep)
            if ep + 1 >= epochs_min and pat >= patience:
                self.log._log(f"{model_name} early stop @{ep+1} (min {epochs_min}, patience {patience})")
                break
            clear_memory()
        return {"epochs_run": epochs_run, "best_val": best_val,
                "epochs_done": (epochs_run[-1] + 1) if epochs_run else epochs_done}

    def _ckpt_state(self, model, optimizer, scheduler, epoch, best_val):
        from run_pipeline import CURRENT_FEATURE_COLS_SHA
        import torch as _torch
        return {
            "epoch": int(epoch),
            "model": _trainable_state(model),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "rng_states": {
                "torch": _torch.get_rng_state().cpu(),
                "numpy": np.random.get_state(),
                "python": random.getstate(),
            },
            "best_val": float(best_val),
            "n_feat": getattr(self, "n_feat", None),
            "feature_cols_sha": CURRENT_FEATURE_COLS_SHA,
        }

    def _gpu_util(self):
        try:
            import pynvml
            pynvml.nvmlInit()
            h = pynvml.nvmlDeviceGetHandleByIndex(self.device.index or 0)
            return float(pynvml.nvmlDeviceGetUtilizationRates(h).gpu)
        except Exception:
            return 0.0

    def _gpu_mem(self):
        try:
            import pynvml
            pynvml.nvmlInit()
            h = pynvml.nvmlDeviceGetHandleByIndex(self.device.index or 0)
            return float(pynvml.nvmlDeviceGetMemoryInfo(h).used) / 1e6
        except Exception:
            return 0.0

    def set_val_meta(self, times, stations, n_feat):
        self._val_times = times
        self._val_stations = stations
        self.n_feat = n_feat
