#!/usr/bin/env python3
"""chronos_model.py — Chronos-2 adapter (amazon/chronos-2, 1.1B).

transformers v5 REMOVED the Chronos classes (ChronosTokenizer /
ChronosConfig were deprecated in 4.5x and deleted in v5), so Chronos-2 is
loaded through the official standalone package `chronos-forecasting`
(pip install chronos-forecasting==2.3.2).

The adapter (verified against chronos-forecasting 2.3.2 source):

  - Chronos2Model.from_pretrained("amazon/chronos-2", dtype=bf16) — a
    transformers PreTrainedModel whose forward() takes RAW context values
    (no tokenizer step at the model-call level):
        model(context=(B,48), future_target=(B,P), future_target_mask=(B,P),
              num_output_patches=1) -> Chronos2Output(loss, quantile_preds)
  - the model's internal loss (quantile-regression style) is the training
    objective — this is the canonical Chronos-2 fine-tuning loss (the
    package's own Chronos2Trainer trains on it),
  - LoRA (PEFT) on the MHA q/v/o projections: chronos-forecasting 2.3.2's
    chronos/chronos2/layers.py defines MHA.q/k/v/o as bias-free nn.Linear.
    Targets are probed against model.named_modules() at build time and a
    clear RuntimeError is raised if nothing matches,
  - context/future_target are fed in bf16; future_target must be the RAW
    WHTH value (the model rescales it with the loc/scale it computes from
    the context),
  - evaluation: quantile_preds (B, num_quantiles, P) -> median quantile at
    the first output-patch step -> physics_correct.
"""
import os, math
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from run_pipeline import clear_memory
from training_logger import DeadlineReached
from models import evaluate_window_predictions


class ChronosWindowDataset(Dataset):
    """Raw WHTH windows for Chronos (contexts must be positive and unscaled)."""

    def __init__(self, whth, y, starts, L=48):
        self.whth = np.asarray(whth, dtype=np.float32)
        self.y = np.asarray(y, dtype=np.float32)
        self.starts = np.asarray(starts, dtype=np.int64)
        self.L = L

    def __len__(self):
        return len(self.starts)

    def __getitem__(self, i):
        s = self.starts[i]
        return self.whth[s:s+self.L], self.y[s+self.L]


# chronos-forecasting 2.3.2 (chronos/chronos2/layers.py) builds the attention
# block MHA from bias-free nn.Linear projections named q, k, v, o. Only these
# leaf names are valid LoRA targets; they are probed against the loaded model
# at build time instead of being trusted from documentation.
_LORA_TARGET_CANDIDATES = ("q", "v", "o")


def _select_lora_targets(model, log, candidates=_LORA_TARGET_CANDIDATES):
    """Match LoRA leaf names against the real nn.Linear modules of `model`.

    Returns ``(targets, matched_names)``: the candidate leaf names that hit at
    least one Linear module (passed to ``LoraConfig``) and the full module
    names that will be adapted. Raises RuntimeError listing the available
    Linear modules if no candidate matches.
    """
    linear_names = [n for n, m in model.named_modules() if isinstance(m, nn.Linear)]
    targets, matched_names = [], []
    for cand in candidates:
        hits = [n for n in linear_names if n == cand or n.endswith("." + cand)]
        if hits:
            targets.append(cand)
            matched_names.extend(hits)
            log._log(f"  LoRA target {cand!r}: {len(hits)} nn.Linear module(s) matched")
        else:
            log._log(f"  LoRA target {cand!r}: no nn.Linear modules matched")
    if not targets:
        preview = linear_names[:60]
        raise RuntimeError(
            f"LoRA target selection matched no nn.Linear modules in "
            f"{type(model).__name__} (candidates={list(candidates)}). "
            f"Available nn.Linear modules ({len(linear_names)} total, first "
            f"{len(preview)}): {', '.join(preview) if preview else '<none>'}"
        )
    log._log(f"Chronos-2 LoRA: adapting {len(matched_names)} nn.Linear modules: "
             + ", ".join(matched_names))
    return targets, matched_names


def build_chronos2(model_id, device, log, r=8, alpha=16, dropout=0.1):
    try:
        from chronos import Chronos2Pipeline  # noqa: F401  (package check)
        from chronos.chronos2.model import Chronos2Model
    except ImportError as e:
        raise RuntimeError(
            "chronos-forecasting package not installed. Install: "
            "pip install chronos-forecasting==2.3.2 (transformers v5 removed "
            "the Chronos classes)."
        ) from e
    from peft import LoraConfig, get_peft_model

    log._log(f"Loading {model_id} (bf16, LoRA, chronos-forecasting)...")
    load_kwargs = dict(token=True)
    try:
        model = Chronos2Model.from_pretrained(model_id, dtype=torch.bfloat16,
                                              **load_kwargs)
    except TypeError:
        model = Chronos2Model.from_pretrained(model_id, torch_dtype=torch.bfloat16,
                                              **load_kwargs)
    model = model.to(device)

    # Probe the loaded architecture: only adapt nn.Linear leaves that actually
    # exist (chronos-forecasting 2.3.2 MHA has q/k/v/o), and fail loudly rather
    # than handing an empty parameter list to the optimizer.
    targets, target_names = _select_lora_targets(model, log)
    out_patch = int(model.chronos_config.output_patch_size)
    n_quantiles = int(model.num_quantiles)

    # No task_type: TaskType.FEATURE_EXTRACTION selects PEFT's
    # PeftModelForFeatureExtraction wrapper, whose forward always passes
    # input_ids/attention_mask to the base model -- kwargs Chronos2Model does
    # not accept (TypeError at the first forward). The generic PeftModel
    # forwards context/future_target/*kwargs through unchanged.
    lora = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout,
                      target_modules=targets, bias="none")
    model = get_peft_model(model, lora)
    # get_peft_model() already froze every non-adapter parameter, and the LoRA
    # A/B modules live *inside* model.base_model: do NOT blanket-freeze it or
    # the optimizer receives an empty parameter list (the 29859476 failure).
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if n_trainable == 0:
        raise RuntimeError(
            f"Chronos-2 LoRA produced 0 trainable parameters "
            f"(targets={targets}); refusing to build an empty optimizer."
        )
    n_total = sum(p.numel() for p in model.parameters())
    log._log(f"Chronos-2 loaded: {n_trainable:,} trainable / {n_total:,} total "
             f"(output_patch={out_patch}, quantiles={n_quantiles}, "
             f"lora_targets={targets}, adapted_linear={len(target_names)})")
    return model, {"n_trainable": int(n_trainable), "n_total": int(n_total),
                   "output_patch": out_patch, "num_quantiles": n_quantiles,
                   "lora_target_modules": list(targets),
                   "lora_target_count": len(target_names)}


def train_chronos(spec, data, device, recorder, log, hf_token=None):
    try:
        import torch as _torch
        model, info = build_chronos2(spec.model_id, device, log,
                                     r=spec.lora_r, alpha=spec.lora_alpha,
                                     dropout=spec.lora_dropout)
        recorder.update(info)
        recorder.update({
            "quantization": "none (bf16)",
            "lora_target_modules": info["lora_target_modules"],
            "loss": "Chronos2 internal quantile loss on output patch + mask",
            "model_config": {"family": "chronos", "interface": "raw-context forward",
                             "input": "raw WHTH 48-step window (unscaled)"},
        })
        out_patch = info["output_patch"]
        n_q = info["num_quantiles"]
        q_mid = n_q // 2

        train_ds = ChronosWindowDataset(data.whth_train, data.y_train, data.tr_starts)
        val_ds = ChronosWindowDataset(data.whth_val, data.y_val, data.va_starts)
        test_ds = ChronosWindowDataset(data.whth_test, data.y_test, data.te_starts)
        train_ldr = DataLoader(train_ds, spec.batch_size, shuffle=True, drop_last=True)
        val_ldr = DataLoader(val_ds, spec.batch_size, shuffle=False)
        test_ldr = DataLoader(test_ds, spec.batch_size, shuffle=False)
        log._log(f"{spec.id}: train batches {len(train_ldr)}, val {len(val_ldr)}")

        def _batch(batch):
            ctx, y = batch
            B = ctx.shape[0]
            # bf16 forward path (Chronos-2 runs in bf16); the target mask is bool
            ctx = ctx.to(device=device, dtype=_torch.bfloat16)
            # future_target: RAW WHTH 1-step-ahead value at position 0 of the
            # output patch (the model rescales it with the context's loc/scale)
            ft = _torch.zeros(B, out_patch, device=device, dtype=_torch.bfloat16)
            ft[:, 0] = y.to(device=device, dtype=_torch.bfloat16)
            fm = _torch.zeros(B, out_patch, dtype=_torch.bool, device=device)
            fm[:, 0] = True
            return ctx, ft, fm, y

        optim = _torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                                   lr=spec.lr, weight_decay=spec.weight_decay)
        sched = _torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=spec.epochs_max)

        # state_dict() detaches tensors (requires_grad=False), so the
        # trainable-only checkpoint contract has to select entries by *name*.
        trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}

        epochs_done, best_val = 0, float("inf")
        rs = recorder.resume_state()
        if rs and rs["latest_ckpt"]:
            try:
                ck = _torch.load(rs["latest_ckpt"], weights_only=False)
                model.load_state_dict({k: v for k, v in ck["model"].items()
                                       if k in trainable_names}, strict=False)
                optim.load_state_dict(ck["optimizer"])
                sched.load_state_dict(ck["scheduler"])
                best_val = float(ck.get("best_val", float("inf")))
                epochs_done = int(ck.get("epoch", -1)) + 1
            except Exception as e:
                log._log(f"{spec.id} resume failed ({str(e)[:200]}); from scratch")

        def _val_fn(loader):
            model.eval()
            tot_loss, n = 0.0, 0
            preds, acts = [], []
            with _torch.no_grad():
                for batch in loader:
                    ctx, ft, fm, y = _batch(batch)
                    out = model(context=ctx, future_target=ft,
                                future_target_mask=fm, num_output_patches=1)
                    l = float(out.loss.item()) if out.loss is not None else float("nan")
                    qp = out.quantile_preds
                    if qp is None:  # fallback: pure inference call
                        out2 = model(context=ctx, num_output_patches=1)
                        qp = out2.quantile_preds
                    n += ctx.shape[0]
                    tot_loss += l * ctx.shape[0]
                    preds.extend(qp[:, q_mid, 0].cpu().numpy().tolist())
                    acts.extend(y.numpy().tolist())
            return (tot_loss / max(1, n),
                    {"loss": tot_loss / max(1, n)},
                    np.asarray(preds), np.asarray(acts))

        # Direct loop (Chronos raw-context path; mirrors TrainSession semantics)
        from run_pipeline import CURRENT_FEATURE_COLS_SHA
        import time as _time
        _pat = 0
        for ep in range(epochs_done, spec.epochs_max):
            if spec.deadline_fn and spec.deadline_fn():
                recorder.abort("walltime budget exhausted", status="interrupted")
                return None
            t0 = _time.time()
            model.train()
            tr_loss, n_b = 0.0, 0
            for bi, batch in enumerate(train_ldr):
                ctx, ft, fm, _ = _batch(batch)
                optim.zero_grad()
                out = model(context=ctx, future_target=ft,
                            future_target_mask=fm, num_output_patches=1)
                loss = out.loss
                loss.backward()
                gn = _torch.nn.utils.clip_grad_norm_(model.parameters(), spec.grad_clip)
                optim.step()
                tr_loss += float(loss.item())
                n_b += 1
                if spec.step_log_every and bi % spec.step_log_every == 0:
                    recorder.log_step(ep, bi, {"loss": float(loss.item()),
                                               "grad_norm": float(gn),
                                               "lr": float(optim.param_groups[0]["lr"]),
                                               "samples_per_sec": float((bi+1)*spec.batch_size / max(1e-6, _time.time()-t0))})
            tr_loss /= max(1, n_b)
            v_loss, v_comp, v_preds, v_acts = _val_fn(val_ldr)
            sched.step()
            improved = v_loss < best_val
            if improved:
                best_val = v_loss
                _pat = 0
            else:
                _pat += 1
            state = {"epoch": ep,
                     "model": {n: v for n, v in model.state_dict().items()
                               if n in trainable_names},
                     "optimizer": optim.state_dict(), "scheduler": sched.state_dict(),
                     "best_val": float(best_val), "n_feat": data.n_feat,
                     "feature_cols_sha": CURRENT_FEATURE_COLS_SHA}
            recorder.save_checkpoint(ep, state, is_best=improved)
            recorder.log_epoch(ep, {
                "wall_epoch_start": _time.strftime("%Y-%m-%dT%H:%M:%S", _time.localtime(t0)),
                "wall_epoch_end": _time.strftime("%Y-%m-%dT%H:%M:%S"),
                "epoch_duration_s": round(_time.time() - t0, 2),
                "train_loss": float(tr_loss), "val_loss": float(v_loss),
                "loss_components": v_comp, "lr": float(optim.param_groups[0]["lr"]),
                "grad_norm_mean": 0.0, "grad_norm_max": 0.0,
                "is_best": improved, "best_val_loss": float(best_val),
                "early_stop_patience": spec.early_stop_patience,
                "samples_seen": (ep + 1) * len(train_ds),
                "batches_per_epoch": n_b,
                "gpu_util_pct": 0.0, "gpu_mem_mb": 0.0,
            })
            recorder.update({"epochs_done": ep + 1, "best_val": float(best_val)})
            log._log(f"{spec.id} Ep {ep+1:3d}/{spec.epochs_max} Loss {tr_loss:.6f} "
                     f"Val {v_loss:.6f} {'*BEST*' if improved else ''}")
            if ep + 1 >= spec.epochs_min and _pat >= spec.early_stop_patience:
                log._log(f"{spec.id} early stop @{ep+1}")
                break
            clear_memory()

        best_path = os.path.join(recorder.ckpt_dir, "best.pt")
        if os.path.exists(best_path):
            ck = _torch.load(best_path, weights_only=False)
            model.load_state_dict({k: v for k, v in ck["model"].items()
                                   if k in trainable_names}, strict=False)
            best_val = float(ck.get("best_val", best_val))
        model.eval()
        preds, acts = [], []
        with _torch.no_grad():
            for batch in test_ldr:
                ctx, _, _, y = _batch(batch)
                out = model(context=ctx, num_output_patches=1)
                qp = out.quantile_preds
                preds.extend(qp[:, q_mid, 0].cpu().numpy().tolist())
                acts.extend(y.numpy().tolist())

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
