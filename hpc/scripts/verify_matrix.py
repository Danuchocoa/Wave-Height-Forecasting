#!/usr/bin/env python3
"""
verify_matrix.py — validate the multi-model experiment matrix and audit the
per-run persistence schema.

Usage:
  python scripts/verify_matrix.py --offline            # yaml-only validation
  python scripts/verify_matrix.py                      # + HF hub reachability
  python scripts/verify_matrix.py --summary RUNS_DIR   # leaderboard / counts
  python scripts/verify_matrix.py --check RUN_DIR      # 21-category audit
"""
import argparse, json, os, sys, glob

REQUIRED_MODELS = [
    "google/timesfm-3.0-pytorch",
    "amazon/chronos-2",
    "ChengShengchuan/moirai-2.0-R-small",
    "Qwen/Qwen3-8B",
    "meta-llama/Llama-3.1-8B-Instruct",
]

CATEGORIES = {  # category -> files that satisfy it inside a run dir
    "01_train_val_test_metrics":       ["results.json", "test_predictions.csv"],
    "02_loss_and_components":          ["epochs.jsonl", "steps.jsonl"],
    "03_predictions_and_targets":      ["test_predictions.csv", "predictions_epoch_*.csv"],
    "04_lr_scheduler_state":           ["epochs.jsonl", "checkpoints/*.pt"],
    "05_optimizer_state":              ["checkpoints/*.pt"],
    "06_gradient_statistics":          ["epochs.jsonl", "steps.jsonl"],
    "07_batch_step_info":              ["steps.jsonl"],
    "08_epoch_duration_timestamps":    ["epochs.jsonl"],
    "09_throughput_samples_tokens":    ["steps.jsonl", "epochs.jsonl"],
    "10_gpu_util_gpu_memory":          ["system.jsonl", "epochs.jsonl"],
    "11_cpu_ram_usage":                ["system.jsonl"],
    "12_checkpoints_model_state":      ["checkpoints/*.pt"],
    "13_seeds_reproducibility":        ["run.json"],
    "14_dataset_split_info":           ["run.json"],
    "15_samples_batches_counts":       ["run.json", "epochs.jsonl"],
    "16_hyperparameters_config":       ["run.json"],
    "17_model_configuration":          ["run.json"],
    "18_parameter_counts":             ["run.json"],
    "19_early_stopping_checkpoint":    ["epochs.jsonl", "run.json"],
    "20_warnings_errors":              ["errors.log"],
    "21_other_useful":                 ["run.json"],
}


def _glob_ok(run_dir, pattern):
    return len(glob.glob(os.path.join(run_dir, pattern))) > 0


def check_offline(yaml_path):
    import yaml
    cfg = yaml.safe_load(open(yaml_path))
    runs = cfg["runs"]
    errors, warnings = [], []

    models = {}
    for r in runs:
        models.setdefault(r["model_key"], []).append(r)
    if len(runs) != 18:
        errors.append(f"expected 18 runs, got {len(runs)}")
    if len(models) != 6:
        errors.append(f"expected 6 models, got {len(models)}: {sorted(models)}")
    for m, rs in models.items():
        if len(rs) < 3:
            errors.append(f"model {m} has only {len(rs)} hyperparameter configs")
    ids = [r["model_id"] for r in runs]
    for req in REQUIRED_MODELS:
        if req not in ids:
            errors.append(f"required hub ID missing: {req}")
    extra = [i for i in ids if i not in REQUIRED_MODELS]
    if not extra:
        errors.append("no 6th model present (at least one additional model required)")
    else:
        print(f"  6th model(s): {extra}")
    prios = sorted(r["priority"] for r in runs)
    if prios != list(range(1, len(runs) + 1)):
        errors.append(f"priorities not contiguous 1..{len(runs)}: {prios}")
    for r in runs:
        if not (0 < r["epochs_min"] <= r["epochs_max"]):
            errors.append(f"{r['id']}: epochs_min/epochs_max invalid")
        if "family" not in r:
            errors.append(f"{r['id']}: missing family")
    # every family has a trainer in src/models
    registry = {"decoder_llm": "decoder_llm.py", "timesfm": "timesfm_model.py",
                "chronos": "chronos_model.py", "moirai": "moirai_model.py"}
    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "src", "models")
    for fam, fname in registry.items():
        if not os.path.exists(os.path.join(src, fname)):
            errors.append(f"family {fam}: trainer file {fname} missing")
    # no GBR/FPT remnants in the pipeline
    pipe = os.path.join(src, "..", "run_pipeline.py")
    text = open(pipe).read()
    for banned in ["FastPatchTransformer", "train_fpt", "train_gbr", "GradientBoosting",
                   "RandomizedSearchCV", "build_pllama", "train_llama"]:
        if banned in text:
            errors.append(f"run_pipeline.py still contains '{banned}'")

    if errors:
        print("OFFLINE CHECK: FAIL")
        for e in errors:
            print(f"  [ERR] {e}")
        return False
    print(f"OFFLINE CHECK: OK — {len(runs)} runs, {len(models)} models, "
          f">=3 hp each, hub IDs exact, priorities 1..{len(runs)}")
    return True


def check_hub():
    from huggingface_hub import HfApi
    api = HfApi()
    token = os.environ.get("HF_TOKEN") or None
    print("HUB CHECK:")
    all_ok = True
    for mid in REQUIRED_MODELS:
        try:
            info = api.model_info(mid, token=token)
            gated = getattr(info, "gated", None)
            print(f"  [OK]   {mid} (gated={gated})")
        except Exception as e:
            all_ok = False
            print(f"  [FAIL] {mid}: {type(e).__name__}: {e}")
    return all_ok


def check_run(run_dir):
    print(f"RUN CHECK: {run_dir}")
    missing = []
    for cat, patterns in CATEGORIES.items():
        ok = any(_glob_ok(run_dir, p) for p in patterns)
        if not ok:
            missing.append((cat, patterns))
    if missing:
        print("  MISSING:")
        for cat, pats in missing:
            print(f"    {cat}: none of {pats}")
        return False
    # content sanity on the JSONL files
    for f in ("epochs.jsonl", "steps.jsonl"):
        p = os.path.join(run_dir, f)
        if os.path.exists(p):
            with open(p) as fh:
                lines = fh.readlines()
            for i, ln in enumerate(lines[-2:]):
                try:
                    json.loads(ln)
                except Exception:
                    print(f"  [ERR] {f}: line {len(lines)-2+i+1} is not valid JSON")
                    return False
    print(f"  OK — all {len(CATEGORIES)} persistence categories present")
    return True


def summary(runs_dir):
    idx = os.path.join(runs_dir, "index.jsonl")
    if not os.path.exists(idx):
        print("no index.jsonl yet")
        return
    rows = {}
    for line in open(idx):
        try:
            r = json.loads(line)
        except Exception:
            continue
        rows[r["run_id"]] = r
    statuses = {}
    for r in rows.values():
        statuses[r.get("status")] = statuses.get(r.get("status"), 0) + 1
    done = [r for r in rows.values() if r.get("status") == "completed"]
    print(f"SUMMARY: {len(rows)} runs indexed | statuses: {statuses}")
    print(f"{'model':12s} {'hp':4s} {'status':18s} {'test_rmse':>9s} {'test_r2':>7s} {'epochs':>7s}")
    for r in sorted(rows.values(), key=lambda x: (x.get("model") or "", x.get("hp") or "")):
        print(f"{str(r.get('model')):12s} {str(r.get('hp')):4s} {str(r.get('status')):18s} "
              f"{str(r.get('test_rmse')):>9s} {str(r.get('test_r2')):>7s} "
              f"{str(r.get('epochs_done')):>7s}")
    csv_path = os.path.join(runs_dir, "all_runs_summary.csv")
    if os.path.exists(csv_path):
        print(f"leaderboard: {csv_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--summary", default=None, metavar="RUNS_DIR")
    ap.add_argument("--check", default=None, metavar="RUN_DIR")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    yaml_path = args.config or os.path.join(here, "..", "..", "config", "experiments.yaml")
    yaml_path = os.path.abspath(yaml_path)

    if args.summary:
        summary(args.summary)
        sys.exit(0)
    if args.check:
        sys.exit(0 if check_run(args.check) else 1)

    ok = check_offline(yaml_path)
    if not ok:
        sys.exit(1)
    if not args.offline:
        ok2 = check_hub()
        sys.exit(0 if (ok and ok2) else 1)
