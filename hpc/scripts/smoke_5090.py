#!/usr/bin/env python3
"""smoke_5090.py — hard pre-flight gate for the local RTX 5090 round.

Run inside WSL2 AFTER `huggingface-cli login`:

    python scripts/smoke_5090.py            # all 3 models x both configs
    python scripts/smoke_5090.py --models gemma3_4b

For each (model, hidden) x {frozen, full} it builds the model through the
trainer's exact builder and runs one forward + backward, asserting:
  - config.hidden_size matches the YAML (catches Gemma 2560 / Ministral 4096)
  - full:   LoRA adapters receive gradients
  - frozen: ONLY proj/pos_emb/norm/head are trainable; the backbone gets no
            gradients and has requires_grad=False everywhere
  - n_trainable > 0 in both configs (empty-optimizer guard)

This validates the top risk (bitsandbytes NF4 on sm_120 / Blackwell) in
minutes, not after a day of runs, and warms the HF cache. Exit 0 = proceed.
"""
import os, sys, time, argparse, warnings
warnings.filterwarnings("ignore")
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from run_pipeline import Logger, clear_memory  # noqa: E402

LOG = Logger()
FAILURES = []

MODELS = [
    ("qwen3_8b",      "Qwen/Qwen3-8B",              4096),
    ("gemma3_4b",     "google/gemma-3-4b-pt",       2560),
    ("ministral3_8b", "mistralai/Ministral-3-8B-Instruct-2512", 4096),
]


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
                   help="model keys to probe (default: all); one of qwen3_8b gemma3_4b ministral3_8b")
    args = p.parse_args()
    only = set(args.models)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"probe device: {device} | HF_TOKEN: "
          f"{'set' if os.environ.get('HF_TOKEN') else 'via huggingface-cli login'}")
    print("=" * 70)

    from models.decoder_llm import build_decoder_llm

    for key, model_id, hidden in MODELS:
        if only and key not in only:
            continue

        def _check(mid=model_id, h=hidden, use_lora=True):
            model, info = build_decoder_llm(mid, h, 35, None, device, LOG, lora=use_lora)
            if int(info.get("n_trainable", 0)) <= 0:
                raise RuntimeError(f"{mid}: 0 trainable parameters")
            # Gemma nests hidden_size under config.text_config; a genuine
            # mismatch also fails inside the forward (inputs_embeds width).
            cfg = model.encoder.config
            hs = getattr(cfg, "hidden_size", None)
            if not isinstance(hs, int):
                hs = getattr(getattr(cfg, "text_config", None), "hidden_size", None)
            if isinstance(hs, int) and hs != h:
                raise RuntimeError(f"{mid}: hidden_size {hs} != {h}")
            out = model(torch.randn(2, 48, 35, device=device))
            out.float().mean().backward()
            if use_lora:
                n_grads = sum(1 for n, q in model.named_parameters()
                              if "lora_" in n and q.grad is not None)
                if n_grads == 0:
                    raise RuntimeError(f"{mid}: LoRA adapters received no gradient")
                detail = f"{info['n_trainable']:,} trainable, {n_grads} LoRA grads"
            else:
                trainable = [n for n, q in model.named_parameters() if q.requires_grad]
                rogue = [n for n in trainable
                         if not any(n.startswith(s) for s in ("proj.", "pos_emb", "norm.", "head."))]
                if rogue:
                    raise RuntimeError(f"{mid}: frozen config left {len(rogue)} "
                                       f"non-wrapper params trainable: {rogue[:5]}")
                enc_grads = sum(1 for n, q in model.named_parameters()
                                if n.startswith("encoder.") and q.grad is not None)
                if enc_grads:
                    raise RuntimeError(f"{mid}: backbone received {enc_grads} grads")
                detail = f"{info['n_trainable']:,} trainable (wrapper only), 0 backbone grads"
            del model
            clear_memory()
            return detail

        probe(f"{model_id} (frozen, hidden={hidden})", lambda: _check(use_lora=False))
        probe(f"{model_id} (QLoRA, hidden={hidden})", lambda: _check(use_lora=True))

    print("=" * 70)
    if FAILURES:
        print(f"SMOKE FAILED ({len(FAILURES)}): {FAILURES}")
        print("Do NOT start the run matrix until every [FAIL] is fixed.")
        sys.exit(1)
    print("SMOKE OK - NF4 + both configs verified on this GPU; HF cache warm")


if __name__ == "__main__":
    main()
