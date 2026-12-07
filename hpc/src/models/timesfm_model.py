#!/usr/bin/env python3
"""timesfm_model.py — TimesFM-3.0-200M adapter (google/timesfm-3.0-pytorch).

TimesFM 3.0 ships as the standalone `timesfm` PyPI package (>=3.0.2); the
old TimesFm/TimesFmCheckpoint API was replaced. The adapter (verified
against timesfm 3.0.2 source):

  1. loads the torch model directly from the HF repo via the
     PyTorchModelHubMixin: TimesFM3Torch.from_pretrained(repo, token=...),
  2. projects the multivariate window (B,48,35) to a univariate WHTH series
     (B,48) with a trainable Linear(35->1) — the multivariate information
     enters through this projection,
  3. calls the shipped decode() entry with the RAW 3-D context — decode()
     left-pads to the input-patch boundary itself and expects an optional
     2-D (B, context_len) global mask (bool, True=masked), not (B,1,T):
        model.decode(target=(B,1,T_ctx), horizon=1)
        -> logits (B, num_variates, horizon, num_quantiles)
     timesfm 3.0.2 decorates decode() with @torch.no_grad(); build_timesfm3
     unwraps it via __wrapped__ (torch implements the decorator with
     functools.wraps) so gradients reach the LoRA adapters and the input
     projection. decode() also materialises float32 horizon tensors and
     float32 detrending constants, so the call runs under bf16 autocast to
     match the bf16 backbone weights,
  4. freezes the backbone and applies LoRA (PEFT) to the attention
     projections (query_proj/key_proj/value_proj/out_proj — names verified
     in timesfm3/torch/transformer.py); if none are found it falls back to
     fine-tuning the last modules and records lora_mode in run.json,
  5. trains with MSE on the median-quantile 1-step-ahead point forecast.
"""
import os, math
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from run_pipeline import SeqDataset, clear_memory
from training_logger import TrainSession, DeadlineReached
from models import evaluate_window_predictions


class TimesFMAdapter(nn.Module):
    """(B,48,35) -> Linear(35->1) -> (B,48) WHTH ->
    backbone.decode(target=(B,1,48), horizon=1) (decode left-pads the
    context itself) -> median quantile of the first forecast step -> (B,)."""

    def __init__(self, backbone, n_feat, input_patch_len):
        super().__init__()
        self.backbone = backbone
        self.input_proj = nn.Linear(n_feat, 1)
        self.input_patch_len = int(input_patch_len)

    def forward(self, x):
        compute_dtype = next(self.backbone.parameters()).dtype
        x = x.to(dtype=self.input_proj.weight.dtype)
        # timesfm 3.0.2 decode(): `target` is the RAW (b, u, context_len)
        # series; it left-pads to the input-patch boundary itself with
        # mask=True on the pad. `mask` is an optional (b, context_len) bool
        # global mask (True=masked) — passing (B,1,T) makes decode() build a
        # 4-D target_mask and raises "Tensors must have same number of
        # dimensions: got 4 and 3". No pre-padding / manual mask needed.
        # decode() also creates float32 horizon/trend tensors internally, so
        # autocast to bf16 keeps the bf16 backbone weights valid (otherwise
        # "mat1 and mat2 must have the same dtype, but got Float and
        # BFloat16").
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16,
                            enabled=(compute_dtype == torch.bfloat16)):
            u = self.input_proj(x).squeeze(-1)                 # (B,48)
            logits = self.backbone.decode(target=u.unsqueeze(1), horizon=1)
        # logits: (B, num_variates, horizon, num_quantiles)
        q_mid = logits.shape[-1] // 2
        return logits[:, 0, 0, q_mid].float().view(-1)         # (B,)


def build_timesfm3(model_id, device, log, r=8, alpha=16, dropout=0.1):
    try:
        import timesfm  # noqa: F401
        from timesfm import TimesFM3Torch
    except ImportError as e:
        raise RuntimeError(
            "timesfm package not installed (needed: >=3.0.2, the TimesFM 3.0 "
            "rewrite). Install: pip install timesfm==3.0.2 — the old "
            "TimesFm/TimesFmCheckpoint API no longer exists."
        ) from e

    from peft import LoraConfig, get_peft_model

    # timesfm 3.0.2 ships TimesFM3Torch.decode decorated with @torch.no_grad()
    # (verified in the wheel: timesfm3/torch/model.py). Left in place it
    # detaches the loss from every trainable parameter, so loss.backward()
    # would raise "element 0 of tensors does not require grad". torch applies
    # the decorator with functools.wraps, so __wrapped__ is the undecorated
    # function; swap it in once for this process (behaviour is otherwise
    # identical — decode has no torch.inference_mode of its own).
    raw_decode = getattr(TimesFM3Torch.decode, "__wrapped__", None)
    if raw_decode is not None:
        TimesFM3Torch.decode = raw_decode

    log._log(f"Loading {model_id} (TimesFM3Torch, LoRA)...")
    load_kwargs = dict(token=True)
    try:
        tfm = TimesFM3Torch.from_pretrained(model_id, **load_kwargs)
    except TypeError:
        load_kwargs.pop("token", None)
        tfm = TimesFM3Torch.from_pretrained(model_id, **load_kwargs)
    tfm = tfm.to(dtype=torch.bfloat16).to(device)
    input_patch_len = int(getattr(tfm, "input_patch_len", 32))

    # LoRA targets: attention projections (names verified in 3.0.2 source)
    cand = ("query_proj", "key_proj", "value_proj", "out_proj")
    module_names = {n for n, _ in tfm.named_modules()}
    targets = sorted({t for t in cand if any(t == n.rsplit(".", 1)[-1]
                                             for n in module_names)})
    lora_mode = "lora" if targets else "last_modules_ft"
    if targets:
        lora = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout,
                          target_modules=list(targets), bias="none")
        # get_peft_model already freezes every non-adapter weight. Do NOT loop
        # over tfm.base_model: that is the LoraModel and CONTAINS the adapters
        # (the old loop froze them -> "0 trainable" in job 29859476).
        tfm = get_peft_model(tfm, lora)
    else:
        # fallback: unfreeze the last 30 modules (full fine-tune of the tail)
        for m in list(tfm.modules())[-30:]:
            for p in m.parameters():
                p.requires_grad = True
    n_trainable = sum(p.numel() for p in tfm.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in tfm.parameters())
    log._log(f"TimesFM-3.0 loaded: {n_trainable:,} trainable / {n_total:,} total "
             f"(mode={lora_mode}, input_patch_len={input_patch_len}, "
             f"lora_targets={targets})")

    # Build the adapter in the backbone's compute dtype (bf16): input_proj is
    # the only trainable module outside LoRA and a float32 weight against the
    # bf16 backbone is what produced the mat1/mat2 dtype error. It stays a
    # regular nn.Parameter, so it is still collected by the optimizer.
    bb_dtype = next(tfm.parameters()).dtype
    model = TimesFMAdapter(tfm, 35, input_patch_len).to(device=device,
                                                        dtype=bb_dtype)
    return model, {"n_trainable": int(n_trainable), "n_total": int(n_total),
                   "lora_mode": lora_mode, "input_patch_len": input_patch_len,
                   "lora_targets": targets}


def train_timesfm(spec, data, device, recorder, log, hf_token=None):
    try:
        import torch as _torch
        model, info = build_timesfm3(spec.model_id, device, log,
                                     r=spec.lora_r, alpha=spec.lora_alpha,
                                     dropout=spec.lora_dropout)
        recorder.update(info)
        recorder.update({
            "quantization": "none (bf16 backbone)",
            "model_config": {"family": "timesfm", "interface": "decode(horizon=1)",
                             "input": "(B,48,35) -> Linear(35->1) -> (B,48) context"},
        })

        train_ds = SeqDataset(data.X_train_s, data.y_train, valid=data.tr_starts)
        val_ds = SeqDataset(data.X_val_s, data.y_val, valid=data.va_starts)
        test_ds = SeqDataset(data.X_test_s, data.y_test, valid=data.te_starts)
        train_ldr = DataLoader(train_ds, spec.batch_size, shuffle=True, drop_last=True)
        val_ldr = DataLoader(val_ds, spec.batch_size, shuffle=False)
        test_ldr = DataLoader(test_ds, spec.batch_size, shuffle=False)

        optim = _torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                                   lr=spec.lr, weight_decay=spec.weight_decay)
        sched = _torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=spec.epochs_max)
        crit = nn.MSELoss()

        epochs_done, best_val = 0, float("inf")
        rs = recorder.resume_state()
        if rs and rs["latest_ckpt"]:
            try:
                ck = _torch.load(rs["latest_ckpt"], weights_only=False)
                tr_names = {n for n, p in model.named_parameters() if p.requires_grad}
                model.load_state_dict({k: v for k, v in ck["model"].items()
                                       if k in tr_names}, strict=False)
                optim.load_state_dict(ck["optimizer"])
                sched.load_state_dict(ck["scheduler"])
                best_val = float(ck.get("best_val", float("inf")))
                epochs_done = int(ck.get("epoch", -1)) + 1
            except Exception as e:
                log._log(f"{spec.id} resume failed ({str(e)[:200]}); from scratch")

        session = TrainSession(recorder, log, device, deadline_fn=spec.deadline_fn)
        session.set_val_meta(data.val_meta["time"][:len(val_ds)],
                             data.val_meta["station"][:len(val_ds)], data.n_feat)
        session.run(model, train_ldr, val_ldr, optim, sched, crit,
                    epochs_max=spec.epochs_max, epochs_min=spec.epochs_min,
                    patience=spec.early_stop_patience, grad_clip=spec.grad_clip,
                    step_log_every=spec.step_log_every, epochs_done=epochs_done,
                    best_val=best_val, model_name=spec.id)

        best_path = os.path.join(recorder.ckpt_dir, "best.pt")
        if os.path.exists(best_path):
            ck = _torch.load(best_path, weights_only=False)
            tr_names = {n for n, p in model.named_parameters() if p.requires_grad}
            model.load_state_dict({k: v for k, v in ck["model"].items()
                                   if k in tr_names}, strict=False)
            best_val = float(ck.get("best_val", best_val))
        model.eval()
        preds, acts = [], []
        with _torch.no_grad():
            for x, y in test_ldr:
                preds.extend(model(x.to(device)).cpu().numpy().tolist())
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
