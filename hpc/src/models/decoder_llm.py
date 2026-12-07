#!/usr/bin/env python3
"""decoder_llm.py — generalized Patch-QLoRA trainer for decoder-only LLMs.

Runs: Qwen/Qwen3-8B (hidden 4096), meta-llama/Llama-3.1-8B-Instruct (4096),
meta-llama/Llama-3.2-3B-Instruct (3072). Same recipe as the removed
build_pllama/train_llama, generalized to any model id + hidden size:

  - 4-bit NF4 + double quantization, bf16 compute, device_map={"":0}
  - LoRA on q/k/v/o projections (names exist in both Llama and Qwen2/3)
  - PatchRegressor wrapper (patch-projection -> encoder -> mean-pool -> head)
  - trainable-only state dicts (bitsandbytes-safe resume)
"""
import os, sys, math, time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW

from run_pipeline import SeqDataset, clear_memory, CURRENT_FEATURE_COLS_SHA
from training_logger import TrainSession, DeadlineReached
from models.patch_regressor import PatchRegressor
from models import evaluate_window_predictions


# ---------------------------------------------------------------------------
# torch<2.5 compatibility shim.
# transformers 5.7.0's bitsandbytes integration calls
# ``model.set_submodule(name, new_module)`` while replacing nn.Linear with
# bnb.nn.Linear4bit during the 4-bit load
# (transformers/integrations/bitsandbytes.py::replace_with_bnb_linear, also
# dequantize_and_replace). torch 2.4.1's nn.Module does not have that method
# (added in torch 2.5.0). This reproduces torch v2.5.0's implementation exactly
# (torch/nn/modules/module.py, v2.5.0 lines 728-788): empty target -> ValueError,
# traverse the dotted path with getattr/isinstance checks, then setattr the
# child on its parent (which replaces the existing entry in _modules).
# ---------------------------------------------------------------------------
def _install_set_submodule_shim():
    if hasattr(torch.nn.Module, "set_submodule"):
        return

    def set_submodule(self, target, module):
        if target == "":
            raise ValueError("Cannot set the submodule without a target name!")
        atoms = target.split(".")
        name = atoms.pop(-1)
        mod = self
        for item in atoms:
            if not hasattr(mod, item):
                raise AttributeError(
                    mod._get_name() + " has no attribute `" + item + "`")
            mod = getattr(mod, item)
            # Use isinstance instead of type here to also handle subclass of nn.Module
            if not isinstance(mod, torch.nn.Module):
                raise AttributeError("`" + item + "` is not an nn.Module")
        setattr(mod, name, module)

    torch.nn.Module.set_submodule = set_submodule


_install_set_submodule_shim()


def build_decoder_llm(model_id, hidden, n_feat, hf_token, device, log,
                      r=8, alpha=16, dropout=0.1, lora=True):
    from transformers import AutoModelForCausalLM
    try:
        from transformers import BitsAndBytesConfig
    except ImportError:
        from transformers.quantizers import BitsAndBytesConfig
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, TaskType

    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
    _token = hf_token if hf_token else True

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4")
    # Some checkpoints are published pre-quantized (Mistral3-8B is FP8).
    # bitsandbytes cannot be stacked on top of that, so load with the same
    # quantizer class and dequantize to bf16; the LoRA and frozen paths are
    # unchanged, only the quantization label differs.
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(model_id, token=_token)
    q = getattr(cfg, "quantization_config", None)
    q_method = (q.get("quant_method") if isinstance(q, dict)
                else getattr(q, "quant_method", None))
    pre_quantized = q_method in ("fp8", "mxfp8")
    if pre_quantized:
        from transformers import FineGrainedFP8Config
        quant_cfg = FineGrainedFP8Config(dequantize=True)
        quant_label = f"{q_method} checkpoint dequantized to bf16"
        log._log(f"Loading {model_id} ({quant_label})...")
    else:
        quant_cfg = bnb
        quant_label = "4-bit NF4 double-quant bf16"
        log._log(f"Loading {model_id} in 4-bit...")
    # transformers v5 uses dtype=; v4 uses torch_dtype=. device_map={"":0}
    # pins ALL modules to cuda:0 (auto scattered modules to CPU on MIG).
    load_kwargs = dict(quantization_config=quant_cfg, device_map={"": 0}, token=_token)

    def _load(cls):
        try:
            return cls.from_pretrained(model_id, dtype=torch.bfloat16, **load_kwargs)
        except TypeError:
            return cls.from_pretrained(model_id, torch_dtype=torch.bfloat16,
                                       **load_kwargs)

    try:
        base = _load(AutoModelForCausalLM)
    except ValueError as e:
        # Multimodal checkpoints (e.g. Mistral3Config) are not registered for
        # AutoModelForCausalLM, but their text path still accepts inputs_embeds
        # and returns hidden states, which is all PatchRegressor needs.
        if "Unrecognized configuration class" not in str(e):
            raise
        from transformers import AutoModelForImageTextToText
        log._log(f"{model_id}: loading with AutoModelForImageTextToText")
        base = _load(AutoModelForImageTextToText)
    if not pre_quantized:
        base = prepare_model_for_kbit_training(base)
    base.config.use_cache = False
    # prepare_model_for_kbit_training upcasts some non-quantized weights
    # (norms, and on some checkpoints the output projection) to fp32; a plain
    # nn.Linear then receives bf16 activations and raises a dtype mismatch
    # (observed on Gemma-3). Align every non-quantized parameter with the
    # bf16 compute dtype. Params4bit weights are uint8 and stay untouched.
    n_cast = 0
    for p in base.parameters():
        if p.dtype == torch.float32:
            p.data = p.data.to(torch.bfloat16)
            n_cast += 1
    if n_cast:
        log._log(f"{model_id}: cast {n_cast} fp32 backbone params to bf16")

    if lora:
        lora_cfg = LoraConfig(task_type=TaskType.CAUSAL_LM, r=r, lora_alpha=alpha,
                              lora_dropout=dropout,
                              target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                              bias="none")
        # get_peft_model freezes the backbone and leaves only the adapters
        # trainable; llm.base_model is the LoraModel that CONTAINS the adapters,
        # so it must not be blanket-frozen (that zeroed the LoRA budget).
        llm = get_peft_model(base, lora_cfg)
        n_lora = sum(p.numel() for p in llm.parameters() if p.requires_grad)
    else:
        # Frozen config (paper Table VII "Frozen Llama + proj. + head"):
        # no adapters. prepare_model_for_kbit_training can leave embeddings
        # and norms trainable, so freeze the backbone explicitly — the
        # wrapper's proj/pos_emb/norm/head are the only trainable weights.
        for p in base.parameters():
            p.requires_grad = False
        llm = base
        n_lora = 0

    model = PatchRegressor(llm, n_feat, hidden)
    # Move wrapper layers to the GPU (base model already pinned by device_map).
    # The 4-bit backbone runs bf16 compute, so cast the wrapper layers to bf16
    # on CUDA to match its activations; CPU smoke tests keep fp32.
    wrapper_dtype = (torch.bfloat16 if torch.device(device).type == "cuda"
                     else None)
    model.proj = model.proj.to(device=device, dtype=wrapper_dtype)
    model.norm = model.norm.to(device=device, dtype=wrapper_dtype)
    model.head = model.head.to(device=device, dtype=wrapper_dtype)
    model.pos_emb = nn.Parameter(
        model.pos_emb.detach().to(device=device, dtype=wrapper_dtype))
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    log._log(f"{model_id}: {n_trainable:,} trainable / {n_total:,} total "
             f"(LoRA {n_lora:,})")
    return model, {"n_trainable": int(n_trainable), "n_total": int(n_total),
                   "hidden": int(hidden), "quantization": quant_label}


def train_decoder_llm(spec, data, device, recorder, log, hf_token=None):
    try:
        import torch as _torch
        model, info = build_decoder_llm(spec.model_id, spec.hidden, data.n_feat,
                                        hf_token, device, log,
                                        r=spec.lora_r, alpha=spec.lora_alpha,
                                        dropout=spec.lora_dropout, lora=spec.lora)
        recorder.update(info)
        recorder.update({
            "quantization": info["quantization"],
            "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"] if spec.lora else [],
            "patch_size": 12, "seq_len": 48, "n_patches": 4,
            "model_config": {
                "family": "decoder_llm", "hidden": spec.hidden,
                "head": "hidden->256->1", "pool": "mean over patches",
            },
            "transformers_version": _torch.__version__,
        })

        train_ds = SeqDataset(data.X_train_s, data.y_train, valid=data.tr_starts)
        val_ds = SeqDataset(data.X_val_s, data.y_val, valid=data.va_starts)
        test_ds = SeqDataset(data.X_test_s, data.y_test, valid=data.te_starts)
        train_ldr = DataLoader(train_ds, spec.batch_size, shuffle=True, drop_last=True)
        val_ldr = DataLoader(val_ds, spec.batch_size, shuffle=False)
        test_ldr = DataLoader(test_ds, spec.batch_size, shuffle=False)
        log._log(f"{spec.id}: train batches {len(train_ldr)}, val {len(val_ldr)}")

        optim = AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                      lr=spec.lr, weight_decay=spec.weight_decay)
        sched = _torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=spec.epochs_max)
        crit = nn.MSELoss()

        # resume (trainable-only state dict; bitsandbytes-safe)
        epochs_done, best_val = 0, float("inf")
        rs = recorder.resume_state()
        if rs and rs["latest_ckpt"]:
            try:
                ck = _torch.load(rs["latest_ckpt"], weights_only=False)
                tr_names = {n for n, p in model.named_parameters() if p.requires_grad}
                filtered = {k: v for k, v in ck["model"].items() if k in tr_names}
                if filtered:
                    model.load_state_dict(filtered, strict=False)
                    optim.load_state_dict(ck["optimizer"])
                    sched.load_state_dict(ck["scheduler"])
                    best_val = float(ck.get("best_val", float("inf")))
                    epochs_done = int(ck.get("epoch", -1)) + 1
                    log._log(f"RESUMED {spec.id} from {rs['latest_ckpt']}: "
                             f"epoch {epochs_done}, best val {best_val:.6f}")
            except Exception as e:
                log._log(f"{spec.id} resume failed ({str(e)[:200]}); from scratch")

        va_times = data.val_meta["time"][:len(val_ds)] if hasattr(data, "val_meta") else None
        session = TrainSession(recorder, log, device, deadline_fn=spec.deadline_fn)
        session.set_val_meta(
            data.val_meta["time"][:len(val_ds)],
            data.val_meta["station"][:len(val_ds)],
            data.n_feat)

        session.run(model, train_ldr, val_ldr, optim, sched, crit,
                    epochs_max=spec.epochs_max, epochs_min=spec.epochs_min,
                    patience=spec.early_stop_patience, grad_clip=spec.grad_clip,
                    step_log_every=spec.step_log_every, epochs_done=epochs_done,
                    best_val=best_val, model_name=spec.id)

        # load best checkpoint for the final evaluation
        best_path = os.path.join(recorder.ckpt_dir, "best.pt")
        if os.path.exists(best_path):
            ck = _torch.load(best_path, weights_only=False)
            tr_names = {n for n, p in model.named_parameters() if p.requires_grad}
            model.load_state_dict({k: v for k, v in ck["model"].items() if k in tr_names},
                                  strict=False)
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
        cause = e.__cause__ or e.__context__
        if cause is not None:
            recorder.error(f"root cause: {type(cause).__name__}: {cause}")
        return None
