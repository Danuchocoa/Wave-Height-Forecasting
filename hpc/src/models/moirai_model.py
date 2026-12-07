#!/usr/bin/env python3
"""moirai_model.py — Moirai-2.0-R-small adapter (ChengShengchuan/moirai-2.0-R-small).

A 14M-parameter, patch-based time-series foundation model (uni2ts >=2.0.0).
The 1.x MoiraiForecast API (past_time_features etc.) is gone in uni2ts 2.0;
Moirai-2 loads through Moirai2Module (PyTorchModelHubMixin) and trains
through the Moirai2Forecast wrapper. The adapter fine-tunes ALL parameters
(full FT; the model is tiny) in bf16:

  - input: multivariate windows transposed to (B, T, 35) with
    past_observed_target=1 (0 on padded steps) and past_is_pad,
  - the wrapper forward patches/pads internally and returns quantile
    predictions (B, num_quantiles, prediction_length, 35) — the shipped
    2.0.0 _format_preds keeps target_dim as the last dim,
  - MSE between the median-quantile first forecast step (mean over the 35
    variates) and the 1-step-ahead WHTH target,
  - physics_correct at evaluation.
"""
import os, math
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from run_pipeline import clear_memory
from training_logger import TrainSession, DeadlineReached
from models import evaluate_window_predictions


def build_moirai2r(model_id, device, log):
    try:
        from uni2ts.model.moirai2 import Moirai2Forecast, Moirai2Module
        module = Moirai2Module.from_pretrained(model_id, token=True)
    except Exception as e1:
        # fallback: snapshot_download to a local dir, then load from there
        try:
            from huggingface_hub import snapshot_download
            from uni2ts.model.moirai2 import Moirai2Module
            repo = snapshot_download(model_id, token=True)
            module = Moirai2Module.from_pretrained(repo)
        except Exception as e2:
            raise RuntimeError(
                f"Could not load {model_id}: hub load failed "
                f"({type(e1).__name__}: {e1}); manual load failed "
                f"({type(e2).__name__}: {e2}). Install uni2ts==2.0.0 "
                "and align with the installed version."
            ) from e2
    patch_size = int(getattr(module, "patch_size", 8) or 8)
    model = Moirai2Forecast(
        prediction_length=1, target_dim=35,
        feat_dynamic_real_dim=0, past_feat_dynamic_real_dim=0,
        context_length=48, module=module,
    )
    model = model.to(dtype=torch.bfloat16).to(device)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    log._log(f"Moirai-2.0-R-small loaded: {n_trainable:,} trainable / {n_total:,} total "
             f"(patch_size={patch_size})")
    return model, {"n_trainable": int(n_trainable), "n_total": int(n_total),
                   "patch_size": patch_size}


class MoiraiWindowDataset(Dataset):
    """(B, D, T) windows: D=35 features transposed to the uni2ts convention,
    zero-padded in T to a multiple of patch_size."""

    def __init__(self, X, y, starts, L=48, patch_size=8):
        self.X = np.asarray(X, dtype=np.float32)      # (N, 35)
        self.y = np.asarray(y, dtype=np.float32)
        self.starts = np.asarray(starts, dtype=np.int64)
        self.L = L
        self.pad = (patch_size - L % patch_size) % patch_size
        self.L_pad = L + self.pad

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        s = self.starts[i]
        x = self.X[s:s+self.L].T                       # (35, 48)
        x = np.pad(x, ((0, 0), (0, self.pad)))         # (35, L_pad)
        mask = np.ones_like(x)
        mask[:, self.L:] = 0.0
        return (torch.as_tensor(x), torch.as_tensor(mask),
                torch.as_tensor(self.y[s+self.L], dtype=torch.float32))


def train_moirai(spec, data, device, recorder, log, hf_token=None):
    try:
        import torch as _torch
        model, info = build_moirai2r(spec.model_id, device, log)
        recorder.update(info)
        recorder.update({
            "quantization": "none (bf16)",
            "fine_tune_mode": "full",
            "model_config": {"family": "moirai", "interface": "uni2ts 2.0 Moirai2Forecast",
                             "input": "(B,35,48) multivariate + observed_mask + is_pad"},
        })
        patch_size = info["patch_size"]
        _compute_dtype = next(model.parameters()).dtype
        _amp_enabled = _compute_dtype == _torch.bfloat16

        train_ds = MoiraiWindowDataset(data.X_train_s, data.y_train, data.tr_starts,
                                       patch_size=patch_size)
        val_ds = MoiraiWindowDataset(data.X_val_s, data.y_val, data.va_starts,
                                     patch_size=patch_size)
        test_ds = MoiraiWindowDataset(data.X_test_s, data.y_test, data.te_starts,
                                      patch_size=patch_size)
        train_ldr = DataLoader(train_ds, spec.batch_size, shuffle=True, drop_last=True)
        val_ldr = DataLoader(val_ds, spec.batch_size, shuffle=False)
        test_ldr = DataLoader(test_ds, spec.batch_size, shuffle=False)

        optim = _torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                                   lr=spec.lr, weight_decay=spec.weight_decay)
        sched = _torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=spec.epochs_max)
        crit = nn.MSELoss()

        def _forward(model_, x, mask, y):
            # uni2ts 2.0 Moirai2Forecast convention: (B, T, D) inputs.
            # Cast to the model's compute dtype; mt must stay BOOL because the
            # model derives time ids from it and uses them as rotary indices.
            xt = x.transpose(1, 2).to(device=device, dtype=_compute_dtype)  # (B, T_pad, D)
            mt = mask.transpose(1, 2).to(device=device, dtype=torch.bool)
            yt = y.to(device)
            B = xt.shape[0]
            pt = (mt[:, :, 0] == 0)                    # (B, T_pad): padded steps
            # The shipped PackedScaler returns float32 loc/scale even for bf16
            # target, which promotes the first projection input to float32 and
            # raises "mat1 and mat2 must have the same dtype" against bf16
            # weights. Autocast casts each Linear input back to the model dtype.
            with _torch.autocast(device_type=device.type, dtype=_torch.bfloat16,
                                 enabled=_amp_enabled):
                pred = model_(past_target=xt, past_observed_target=mt, past_is_pad=pt)
            if isinstance(pred, tuple):
                pred = pred[0]
            # Shipped 2.0.0 _format_preds returns (B, num_quantiles,
            # prediction_length, 35) for target_dim=35 (squeeze(-1) is a no-op).
            q_mid = pred.shape[1] // 2
            flat = pred[:, q_mid].float().reshape(B, -1, 35)  # (B, future_time, 35)
            step0 = flat[:, 0, :].mean(dim=-1)                # (B,)
            return step0, yt

        def _step(model_, x, mask, y):
            out, yt = _forward(model_, x, mask, y)
            return crit(out, yt), {}

        def _eval_fn(loader):
            model.eval()
            tot, n = 0.0, 0
            preds, acts = [], []
            with _torch.no_grad():
                for x, mask, y in loader:
                    out, yt = _forward(model, x, mask, y)
                    tot += crit(out, yt).item() * len(yt)
                    n += len(yt)
                    preds.extend(out.cpu().numpy().tolist())
                    acts.extend(yt.cpu().numpy().tolist())
            return tot / max(1, n), {"mse": tot / max(1, n)}, np.asarray(preds), np.asarray(acts)

        epochs_done, best_val = 0, float("inf")
        rs = recorder.resume_state()
        if rs and rs["latest_ckpt"]:
            try:
                ck = _torch.load(rs["latest_ckpt"], weights_only=False)
                model.load_state_dict(ck["model"], strict=False)
                optim.load_state_dict(ck["optimizer"])
                sched.load_state_dict(ck["scheduler"])
                best_val = float(ck.get("best_val", float("inf")))
                epochs_done = int(ck.get("epoch", -1)) + 1
            except Exception as e:
                log._log(f"{spec.id} resume failed ({str(e)[:200]}); from scratch")

        # Custom loop mirroring TrainSession (Moirai forward differs from the
        # standard (B,48,35)->scalar path).
        from run_pipeline import CURRENT_FEATURE_COLS_SHA
        import time as _time
        _pat = 0
        for ep in range(epochs_done, spec.epochs_max):
            if spec.deadline_fn and spec.deadline_fn():
                recorder.abort("walltime budget exhausted", status="interrupted")
                return None
            t0 = _time.time()
            model.train()
            tr_l, n_b = 0.0, 0
            for bi, (x, mask, y) in enumerate(train_ldr):
                optim.zero_grad()
                out, yt = _forward(model, x, mask, y)
                loss = crit(out, yt)
                loss.backward()
                gn = _torch.nn.utils.clip_grad_norm_(model.parameters(), spec.grad_clip)
                optim.step()
                tr_l += loss.item()
                n_b += 1
                if spec.step_log_every and bi % spec.step_log_every == 0:
                    recorder.log_step(ep, bi, {"loss": float(loss.item()),
                                               "grad_norm": float(gn),
                                               "lr": float(optim.param_groups[0]["lr"]),
                                               "samples_per_sec": float((bi+1)*spec.batch_size / max(1e-6, _time.time()-t0))})
            tr_l /= max(1, n_b)
            v_loss, v_comp, v_preds, v_acts = _eval_fn(val_ldr)
            sched.step()
            improved = v_loss < best_val
            if improved:
                best_val = v_loss
                _pat = 0
            else:
                _pat += 1
            state = {"epoch": ep,
                     "model": model.state_dict(),
                     "optimizer": optim.state_dict(), "scheduler": sched.state_dict(),
                     "best_val": float(best_val), "n_feat": data.n_feat,
                     "feature_cols_sha": CURRENT_FEATURE_COLS_SHA}
            recorder.save_checkpoint(ep, state, is_best=improved)
            recorder.log_epoch(ep, {
                "wall_epoch_start": _time.strftime("%Y-%m-%dT%H:%M:%S", _time.localtime(t0)),
                "wall_epoch_end": _time.strftime("%Y-%m-%dT%H:%M:%S"),
                "epoch_duration_s": round(_time.time() - t0, 2),
                "train_loss": float(tr_l), "val_loss": float(v_loss),
                "loss_components": v_comp, "lr": float(optim.param_groups[0]["lr"]),
                "grad_norm_mean": 0.0, "grad_norm_max": 0.0,
                "is_best": improved, "best_val_loss": float(best_val),
                "early_stop_patience": spec.early_stop_patience,
                "samples_seen": (ep + 1) * len(train_ds),
                "batches_per_epoch": n_b,
                "gpu_util_pct": 0.0, "gpu_mem_mb": 0.0,
            })
            recorder.update({"epochs_done": ep + 1, "best_val": float(best_val)})
            log._log(f"{spec.id} Ep {ep+1:3d}/{spec.epochs_max} Tr {tr_l:.6f} "
                     f"Val {v_loss:.6f} {'*BEST*' if improved else ''}")
            if ep + 1 >= spec.epochs_min and _pat >= spec.early_stop_patience:
                log._log(f"{spec.id} early stop @{ep+1}")
                break
            clear_memory()

        best_path = os.path.join(recorder.ckpt_dir, "best.pt")
        if os.path.exists(best_path):
            ck = _torch.load(best_path, weights_only=False)
            model.load_state_dict(ck["model"], strict=False)
        model.eval()
        preds, acts = [], []
        with _torch.no_grad():
            for x, mask, y in test_ldr:
                out, yt = _forward(model, x, mask, y)
                preds.extend(out.cpu().numpy().tolist())
                acts.extend(yt.cpu().numpy().tolist())

        results = evaluate_window_predictions(
            preds, acts, data.te_meta_win, recorder, log, spec.id,
            val_rmse_best=math.sqrt(best_val) if best_val < float("inf") else None)
        recorder.finish(results)
        clear_memory()
        return results
    except DeadlineReached:
        recorder.abort("walltime budget exhausted (clean checkpoint saved)", status="interrupted")
        return None
    except Exception as e:
        recorder.abort(f"{type(e).__name__}: {e}")
        return None
