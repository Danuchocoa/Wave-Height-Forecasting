#!/usr/bin/env python3
"""probe_models.py — GPU probe for all 6 foundation models BEFORE sbatch.

Run under an interactive salloc with a GPU and HF_TOKEN exported:

    salloc --partition=gpu_cuda --gres=gpu:h100:1 --cpus-per-task=16 \
           --mem=100G --time=02:00:00 --account=a_jcu_hpc --qos=gpu
    export HF_TOKEN=hf_...
    python scripts/probe_models.py

For each unique model in the 18-run matrix this calls the trainer's build
function and runs one tiny forward (+backward where cheap), validating the
trainer code against the INSTALLED package APIs (uni2ts 2.0 / timesfm 3.0.2 /
chronos-forecasting 2.3.2 / transformers 5.7) AND pre-populating the HF cache
so the real job does not spend walltime on ~40 GB of downloads.

Exit code 0 = all families OK. Anything [FAIL] must be fixed before sbatch.
"""
import os, sys, time, argparse, warnings
warnings.filterwarnings("ignore")
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from run_pipeline import Logger, clear_memory  # noqa: E402

LOG = Logger()
FAILURES = []


def _need_trainable(info, name):
    """Fail fast on the job-29859476 failure mode: a model whose optimizer
    would receive an empty parameter list (e.g. LoRA adapters frozen)."""
    if int(info.get("n_trainable", 0)) <= 0:
        raise RuntimeError(f"{name}: 0 trainable parameters - the optimizer "
                           "would get an empty parameter list")


def probe(name, fn):
    t0 = time.time()
    try:
        detail = fn()
        print(f"[OK]   {name} ({time.time()-t0:.0f}s){' - ' + detail if detail else ''}")
    except Exception as e:
        FAILURES.append(name)
        print(f"[FAIL] {name}: {type(e).__name__}: {e}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="*", default=[],
                   help="model keys to probe (default: all 6); one of: "
                        "moirai chronos timesfm qwen3 llama31 llama32")
    args = p.parse_args()
    only = set(args.models)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"probe device: {device} | HF_TOKEN: "
          f"{'set' if os.environ.get('HF_TOKEN') else 'MISSING'}")
    print("=" * 70)

    # ------------------------------------------------------------ Moirai 2.0-R
    if not only or "moirai" in only:
        def _moirai():
            from models.moirai_model import build_moirai2r
            model, info = build_moirai2r("ChengShengchuan/moirai-2.0-R-small",
                                         device, LOG)
            _need_trainable(info, "moirai")
            # exact trainer path: bf16 target, BOOL observed mask, bf16 autocast
            dt = next(model.parameters()).dtype
            x = torch.randn(2, 48, 35, device=device, dtype=dt)
            m = torch.ones(2, 48, 35, dtype=torch.bool, device=device)
            pad = torch.zeros(2, 48, dtype=torch.bool, device=device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                enabled=(dt == torch.bfloat16)):
                out = model(past_target=x, past_observed_target=m, past_is_pad=pad)
            if isinstance(out, tuple):
                out = out[0]
            out.float().mean().backward()
            clear_memory()
            return f"forward {tuple(out.shape)} (patch={info['patch_size']})"
        probe("moirai-2.0-R-small (uni2ts 2.0)", _moirai)

    # ------------------------------------------------------------ Chronos-2
    if not only or "chronos" in only:
        def _chronos():
            from models.chronos_model import build_chronos2
            model, info = build_chronos2("amazon/chronos-2", device, LOG)
            _need_trainable(info, "chronos")
            # exact trainer path (_batch): bf16 context + future target
            ctx = torch.rand(2, 48, device=device, dtype=torch.bfloat16) + 0.5
            ft = torch.zeros(2, info["output_patch"], device=device,
                             dtype=torch.bfloat16)
            ft[:, 0] = 0.5
            fm = torch.zeros(2, info["output_patch"], dtype=torch.bool, device=device)
            fm[:, 0] = True
            out = model(context=ctx, future_target=ft, future_target_mask=fm,
                        num_output_patches=1)
            out.loss.backward()
            qp_shape = tuple(out.quantile_preds.shape) if out.quantile_preds is not None else None
            clear_memory()
            return f"loss={float(out.loss):.4f} quantile_preds={qp_shape}"
        probe("amazon/chronos-2 (chronos-forecasting 2.3.2)", _chronos)

    # ------------------------------------------------------------ TimesFM 3.0
    if not only or "timesfm" in only:
        def _timesfm():
            from models.timesfm_model import build_timesfm3
            model, info = build_timesfm3("google/timesfm-3.0-pytorch", device, LOG)
            _need_trainable(info, "timesfm")
            out = model(torch.randn(2, 48, 35, device=device, dtype=torch.bfloat16))
            out.float().mean().backward()
            clear_memory()
            return f"adapter out {tuple(out.shape)} (mode={info['lora_mode']})"
        probe("google/timesfm-3.0-pytorch (timesfm 3.0.2)", _timesfm)

    # ------------------------------------------------------------ Decoder LLMs
    decoder_ids = [("qwen3",   "Qwen/Qwen3-8B", 4096),
                   ("llama31", "meta-llama/Llama-3.1-8B-Instruct", 4096),
                   ("llama32", "meta-llama/Llama-3.2-3B-Instruct", 3072)]
    for key, model_id, hidden in decoder_ids:
        if only and key not in only:
            continue

        def _decoder(mid=model_id, h=hidden):
            from models.decoder_llm import build_decoder_llm
            model, info = build_decoder_llm(mid, h, 35, None, device, LOG)
            _need_trainable(info, mid)
            # float32 input like the DataLoader; PatchRegressor casts it
            out = model(torch.randn(2, 48, 35, device=device))
            out.float().mean().backward()
            n_lora_grads = sum(1 for n, q in model.named_parameters()
                               if "lora_" in n and q.grad is not None)
            if n_lora_grads == 0:
                raise RuntimeError(f"{mid}: LoRA adapters received no gradient")
            del model
            clear_memory()
            return f"out {tuple(out.shape)} ({info['n_trainable']:,} trainable)"
        probe(f"{model_id} (QLoRA)", _decoder)

    print("=" * 70)
    if FAILURES:
        print(f"PROBE FAILED ({len(FAILURES)}): {FAILURES}")
        sys.exit(1)
    print("PROBE OK - all probed families load and run a forward pass")
    print("HF cache is now warm; the training job will skip the big downloads")


if __name__ == "__main__":
    main()
