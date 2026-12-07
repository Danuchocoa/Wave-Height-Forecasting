#!/usr/bin/env python3
"""
build_colab_notebook.py — assemble IMOS_pipeline_colab.ipynb.

Embeds the complete HPC pipeline (hpc/src/, hpc/reporting/, the pre-flight
scripts, and the report config) into a single self-contained Google Colab
notebook via %%writefile cells. The repo remains the single source of truth:
re-run this builder whenever the pipeline changes and the notebook
regenerates in sync (the build stamp in cell 0 records the git SHA).

Usage:
  python scripts/build_colab_notebook.py                 # committed placeholder build
  python scripts/build_colab_notebook.py --personal      # bakes the HF token into dist/
  python scripts/build_colab_notebook.py --emit-tree build/colab_tree   # mirror payloads (static checks)

Token sources for --personal (first wins): --hf-token, scripts/.colab_token
(git-ignored), env IMOS_HF_TOKEN.

Requires: pip install nbformat   (dev-only; never runs inside Colab)
"""

import argparse
import datetime
import os
import subprocess
import sys
from pathlib import Path

try:
    import nbformat as nbf
except ImportError:
    sys.exit("ERROR: nbformat is required to build the notebook.\n"
             "  pip install nbformat")

REPO = Path(__file__).resolve().parent.parent
TOKEN_PLACEHOLDER = "hf_PLACEHOLDER"
TOKEN_SENTINEL = "__HF_TOKEN__"


# =============================================================================
# Writefile manifest: (repo-relative source, runtime target)
# =============================================================================

def writefile_manifest():
    entries = [
        ("hpc/__init__.py",          "/content/imos/hpc/__init__.py"),
        ("hpc/src/run_pipeline.py",  "/content/imos/hpc/src/run_pipeline.py"),
        ("hpc/src/moorings.py",      "/content/imos/hpc/src/moorings.py"),
        ("scripts/colab/env_check_colab.py",     "/content/imos/hpc/scripts/env_check_colab.py"),
        ("scripts/colab/smoke_test_colab.py",    "/content/imos/hpc/scripts/smoke_test_colab.py"),
        ("scripts/colab/extended_test_colab.py", "/content/imos/hpc/scripts/extended_test_colab.py"),
        ("hpc/scripts/profile_bg.py", "/content/imos/hpc/scripts/profile_bg.py"),
    ]
    reporting = sorted((REPO / "hpc" / "reporting").rglob("*.py"))
    for p in reporting:
        rel = p.relative_to(REPO).as_posix()
        entries.append((rel, "/content/imos/" + rel))
    entries.append(("scripts/colab/report_config_colab.yaml",
                    "/content/imos/config/report_config_colab.yaml"))
    return entries


# =============================================================================
# Notebook glue cells
# =============================================================================

CELL_TITLE = """# IMOS Wave Forecasting — Full Pipeline (Google Colab)

**Self-contained notebook build of the HPC pipeline** — the complete training,
prediction and reporting system embedded verbatim from the repo.

- **Build:** git `__GIT_SHA__` on `__BUILD_DATE__` — `__N_FILES__` embedded source files, `__N_LINES__` lines
- **Dataset:** `MyDrive/cleaned_data_merged.csv` — **Outputs:** `MyDrive/IMOS/`
- **GPU:** A100 via `Runtime → Change runtime type` (Colab Pro+; any GPU works, A100 = the paper regime)

**Cells map 1:1 onto the slurm job stages (`hpc/scripts/run_job.slurm`):**

| Cell | slurm stage | What runs |
|---|---|---|
| 1–5 | env bootstrap | fingerprint, Drive mount, pip installs, env vars, source tree |
| 10–12 | pre-flight ladder | `env_check_colab` → `smoke_test_colab` → `extended_test_colab` |
| 14 | train (stage 5) | per-model: `--epochs 80 --batch_size 128 --llama_batch_size 4` (skips trained models) |
| 16 | predict (stage 7) | `--mode predict --model gbr` |
| 18 | report (stage 8) | research report — ~100 figures (PNG 300 DPI + LaTeX) |
| 19 | — | verify + export checklist |

**Usage:** Runtime → GPU (A100) → **Run all**. If the session dies during
training: re-run cells 1–5 and 10–14 — the pipeline resumes from its atomic
checkpoints on Drive.

> ⚠️ **Security:** the HF token lives in the environment cell (owner's
> instruction: token directly in the code). **Llama training is mandatory** —
> this committed build contains a placeholder and FAILS FAST at the env cell;
> the owner's personal build (`dist/`) has the real token. Do not share the
> personal build outside the team — rotate the token at
> huggingface.co/settings/tokens if it leaks."""

CELL_RUNTIME = """# ----------------------------------------------------------------------------
# [1] RUNTIME FINGERPRINT — what this Colab session is made of
# ----------------------------------------------------------------------------
import sys, platform
print("Python     :", sys.version.split()[0], "|", platform.platform())
print("Executable :", sys.executable)

import torch
print("PyTorch    :", torch.__version__)
print("CUDA avail :", torch.cuda.is_available())
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print("GPU        : %s (%.1f GB)" % (p.name, p.total_memory / 1e9))
    if "A100" not in p.name:
        print("NOTE: not an A100. The pipeline runs on any GPU (Llama 4-bit needs")
        print("~7 GB), but the paper's benchmark regime is the A100:")
        print("  Runtime -> Change runtime type -> Hardware accelerator -> A100 GPU")
        print("  (requires Colab Pro+), then Runtime -> Restart and run all.")
else:
    print("WARNING: no GPU detected. Set Runtime -> Change runtime type -> GPU")
    print("(A100 for the paper run), then Runtime -> Restart and run all.")
    print("GBR-only training and the report are possible on CPU.")

for mod in ("numpy", "pandas", "sklearn", "scipy", "matplotlib", "seaborn",
            "statsmodels", "transformers", "peft", "bitsandbytes"):
    try:
        m = __import__(mod)
        print("%-12s %s" % (mod, getattr(m, "__version__", "?")))
    except ImportError:
        print("%-12s NOT INSTALLED (cell 3 installs it)" % mod)"""

CELL_DRIVE = """# ----------------------------------------------------------------------------
# [2] GOOGLE DRIVE — mount, verify the dataset, create the output tree
# ----------------------------------------------------------------------------
import os
from google.colab import drive

if not os.path.isdir("/content/drive/MyDrive"):
    print("Mounting Google Drive (approve the OAuth prompt)...")
    drive.mount("/content/drive", force_remount=True, timeout_ms=600000)

DRIVE_ROOT = "/content/drive/MyDrive"
CSV_DRIVE  = DRIVE_ROOT + "/cleaned_data_merged.csv"
IMOS_DRIVE = DRIVE_ROOT + "/IMOS"

if not os.path.isfile(CSV_DRIVE):
    raise FileNotFoundError(
        "%s not found. Upload cleaned_data_merged.csv to the ROOT of your "
        "Google Drive (MyDrive/), then re-run this cell." % CSV_DRIVE)

for sub in ("outputs", "checkpoints", "reports"):
    os.makedirs(IMOS_DRIVE + "/" + sub, exist_ok=True)

print("Dataset  : %s (%.1f MB)" % (CSV_DRIVE, os.path.getsize(CSV_DRIVE) / 1e6))
print("Outputs  : %s/{outputs, checkpoints, reports}" % IMOS_DRIVE)"""

CELL_INSTALL = """# ----------------------------------------------------------------------------
# [3] DEPENDENCIES — mirrors hpc/environment.yml + the slurm pip list.
#      Colab already ships a CUDA-enabled torch: NEVER reinstall torch here.
# ----------------------------------------------------------------------------
import sys, subprocess

PKGS = [
    "numpy", "pandas", "scipy", "matplotlib", "seaborn",
    "scikit-learn", "statsmodels", "joblib",
    "transformers>=4.36,<6", "accelerate>=0.21", "peft>=0.6",
    "bitsandbytes>=0.45", "tokenizers", "safetensors", "huggingface_hub",
    "pyyaml", "psutil", "networkx", "Pillow",
]
print("Installing (Colab ships the rest, incl. CUDA torch)...")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PKGS], check=True)
print("Dependencies installed.")

# bitsandbytes probe — its CUDA kernels are the classic failure point.
import torch, bitsandbytes as bnb
print("bitsandbytes", bnb.__version__)
if torch.cuda.is_available():
    lin = bnb.nn.Linear4bit(16, 4, bias=False).cuda()
    lin(torch.randn(2, 16, device="cuda"))
    print("[OK] 4-bit kernels functional on this GPU")
else:
    print("[WARN] no GPU yet — kernels probed once a GPU runtime is selected")"""

CELL_ENV = """# ----------------------------------------------------------------------------
# [4] ENVIRONMENT — slurm parity (run_job.slurm env block) with Colab paths
# ----------------------------------------------------------------------------
import os
os.makedirs("/content/hf_cache", exist_ok=True)
os.makedirs("/content/tmp",     exist_ok=True)

os.environ["HF_HOME"]                  = "/content/hf_cache"    # 16 GB Llama base, per session
os.environ["TRANSFORMERS_CACHE"]       = "/content/hf_cache"
os.environ["TMPDIR"]                   = "/content/tmp"
os.environ["CUDA_LAUNCH_BLOCKING"]     = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"]  = "expandable_segments:True"
os.environ["IMOS_SCRATCH"]             = "/content/imos"                # local scratch (tests, profiler)
os.environ["SCRATCH_IMOS"]             = "/content/drive/MyDrive/IMOS"  # durable outputs (report config)

# S1: the HF token is set ONLY via the environment — it never appears on a
# training command line. Per the owner's instruction the token lives directly
# in this notebook code.
HF_TOKEN = "__HF_TOKEN__"
if HF_TOKEN.startswith("hf_PLACEHOLDER") or HF_TOKEN == "__HF_TOKEN__":
    raise RuntimeError(
        "Llama training is REQUIRED and this notebook was built without a real "
        "HF token (placeholder). Rebuild it with:\\n"
        "    python scripts/build_colab_notebook.py --personal --hf-token hf_xxx\\n"
        "and re-upload the personal build from dist/.")
os.environ["HF_TOKEN"] = HF_TOKEN
print("HF_TOKEN configured (value not printed).")"""

CELL_TREE = """# ----------------------------------------------------------------------------
# [5] MATERIALIZE — directory tree + local dataset copy.
#      The cells below this one write the embedded pipeline source (verbatim
#      from the repo) into /content/imos/. Local copy = fast reads for the
#      trainers and report workers; durable outputs stay on Drive.
# ----------------------------------------------------------------------------
import os, shutil

SRC = "/content/imos"
for d in ("hpc/src", "hpc/scripts", "hpc/reporting", "hpc/reporting/plots",
          "config", "outputs"):
    os.makedirs(SRC + "/" + d, exist_ok=True)

LOCAL_CSV = SRC + "/cleaned_data_merged.csv"
DRIVE_CSV = "/content/drive/MyDrive/cleaned_data_merged.csv"
if not (os.path.isfile(LOCAL_CSV)
        and os.path.getsize(LOCAL_CSV) == os.path.getsize(DRIVE_CSV)):
    shutil.copyfile(DRIVE_CSV, LOCAL_CSV)
    print("Copied dataset -> %s (%.1f MB)" % (LOCAL_CSV, os.path.getsize(LOCAL_CSV) / 1e6))
else:
    print("Local dataset copy already up to date.")"""

CELL_ENVCHECK = """# ----------------------------------------------------------------------------
# [10] PRE-FLIGHT 1/3 — environment check (slurm stage: env_check.py)
# ----------------------------------------------------------------------------
import subprocess, sys
r = subprocess.run([sys.executable, "/content/imos/hpc/scripts/env_check_colab.py"],
                   check=False)
print("")
if r.returncode != 0:
    print("WARNING: env_check FAILED — read the output above, fix, then")
    print("Runtime -> Restart and run all (do not skip the checks).")
else:
    print("[OK] env_check passed.")"""

CELL_SMOKE = """# ----------------------------------------------------------------------------
# [11] PRE-FLIGHT 2/3 — smoke test (slurm stage: smoke_test.py, ~60 s)
# ----------------------------------------------------------------------------
import subprocess, sys
r = subprocess.run([sys.executable, "/content/imos/hpc/scripts/smoke_test_colab.py"],
                   check=False)
print("")
if r.returncode != 0:
    print("WARNING: smoke_test FAILED — read the output above and fix before training.")
else:
    print("[OK] smoke_test passed.")"""

CELL_EXTENDED = """# ----------------------------------------------------------------------------
# [12] PRE-FLIGHT 3/3 — extended test (slurm stage: extended_test.py, ~60-90 s)
# ----------------------------------------------------------------------------
import subprocess, sys
r = subprocess.run([sys.executable, "/content/imos/hpc/scripts/extended_test_colab.py"],
                   check=False)
print("")
if r.returncode != 0:
    print("WARNING: extended_test FAILED — read the output above and fix before training.")
else:
    print("[OK] extended_test passed.")"""

CELL_TRAIN_DOC = """### [14] TRAIN — what to expect

- **Durations (A100, whole dataset):** FPT a few minutes; GBR RandomizedSearchCV
  ~15–30 min; Llama ≈ 16 GB base-model download + 80 LoRA epochs (the dominant
  cost, hours).
- **No re-training:** each model trains in its own invocation and is merged
  into `results.json` on Drive. Re-running this cell trains ONLY the models
  still missing from `results.json` (set `RETRAIN = ["gbr"]` to force one).
  - FPT resumes epoch-by-epoch from `checkpoints/fpt_epoch.pt` (model + optimizer + scheduler).
  - Llama resumes from `checkpoints/pllama_best.pt` (LoRA weights; the base model is re-downloaded).
  - GBR has no resume — if forced to retrain, its 15-iteration search re-runs.
- **Failures are shown:** if a model produces no results, the last 50 lines of
  `outputs/pipeline.log` (Drive) are printed and the cell raises — fix the
  cause (usually the HF token/gated-model access) and re-run; nothing re-trains.
- **Finish now:** set `FINISH_NOW = True` to STOP training and evaluate the
  current best checkpoint on the test set immediately (caps `EPOCHS` at the
  best epoch in `pllama_best.pt`, so the training loop runs zero iterations —
  only the base-model download + test evaluation run).
- **Session limits:** a RUNNING cell keeps the VM alive — closing the browser
  tab does not stop it. The ~90-min idle limit applies only BETWEEN cells.
  Colab sessions cap at ~12–24 h, so an 80-epoch Llama run can span several
  sessions: re-run this cell each time and it continues from the best
  checkpoint (skipping everything already trained). To fit the remaining
  epochs into ONE session, set `EPOCHS` lower (e.g. 50) before re-running.
  If the runtime dies, use Runtime -> Disconnect and delete runtime — the
  "Reconnecting" spinner never recovers on its own."""

CELL_TRAIN = """# ----------------------------------------------------------------------------
# [14] TRAIN — slurm stage-5 parity:
#       --epochs 80 --batch_size 128 --llama_batch_size 4, whole dataset, all
#       moorings, no --station. Token via env only (S1).
#
#       ALREADY-TRAINED MODELS ARE SKIPPED: each requested model trains in its
#       own invocation and is merged into results.json on Drive. Re-running
#       this cell after a crash/failure only trains what is missing (Llama
#       resumes from pllama_best.pt, FPT from fpt_epoch.pt). Set RETRAIN to
#       force a model. If a model produces no results, the last lines of
#       outputs/pipeline.log are printed so the cause is visible.
# ----------------------------------------------------------------------------
import os, shutil, subprocess, sys, time, json

MODELS = "all"          # knob: "all" | "fpt" | "gbr" | "llama"   (all = full paper run)
RETRAIN = []            # e.g. ["gbr"] to force re-training despite existing results
EPOCHS = 80             # paper regime: 80. Lower to cap a long Llama run so it
                        # finishes within one Colab session (resume continues
                        # from the best checkpoint; early stopping may trigger
                        # before this cap anyway).
FINISH_NOW = True       # True: STOP training and evaluate the current best
                        # checkpoint on the test set right now (caps EPOCHS at
                        # the best epoch stored in pllama_best.pt, so the loop
                        # runs zero iterations and the pipeline just evaluates).

SRC       = "/content/imos"
OUT       = "/content/drive/MyDrive/IMOS/outputs"
CKPT      = "/content/drive/MyDrive/IMOS/checkpoints"
LOCAL_OUT = SRC + "/outputs"

MODEL_NAMES = {"fpt": "FastPatchTransformer", "gbr": "GradientBoosting",
               "llama": "Llama-3.1-8B+LoRA"}


def _read_results():
    p = OUT + "/results.json"
    if not os.path.isfile(p):
        return {}
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _merge_results(res, new):
    merged = dict(res)
    for k, v in new.items():
        if k == "per_station":
            for lab, ms in v.items():
                merged.setdefault("per_station", {}).setdefault(lab, {}).update(ms)
        elif k == "config":
            cfg = dict(v)
            old_hist = merged.get("config", {}).get("fpt_history")
            if old_hist is not None:
                cfg["fpt_history"] = old_hist   # preserve the FPT training history
            merged["config"] = cfg
        else:
            merged[k] = v
    with open(OUT + "/results.json", "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2)
    return merged


if FINISH_NOW and "llama" in (["fpt", "gbr", "llama"] if MODELS == "all" else [MODELS]):
    import torch as _t
    _ck = CKPT + "/pllama_best.pt"
    if os.path.isfile(_ck):
        try:
            _c = _t.load(_ck, map_location="cpu", weights_only=True)
            if isinstance(_c, dict) and "epoch" in _c:
                EPOCHS = int(_c["epoch"])   # resume starts at epoch+1 -> empty loop
                print("FINISH_NOW: capping EPOCHS at the current best epoch (%d) — "
                      "no further training, evaluating this checkpoint on the "
                      "test set." % (EPOCHS + 1))
        except Exception as _e:
            print("FINISH_NOW: could not read pllama_best.pt (%s) — training "
                  "normally with EPOCHS = %d" % (str(_e)[:120], EPOCHS))
    else:
        print("FINISH_NOW: no pllama_best.pt yet — training normally with "
              "EPOCHS = %d" % EPOCHS)

wanted = ["fpt", "gbr", "llama"] if MODELS == "all" else [MODELS]
res = _read_results()
todo = [m for m in wanted if MODEL_NAMES[m] not in res or m in RETRAIN]
skipped = [m for m in wanted if m not in todo]
if skipped:
    print("Skipping already-trained models:", ", ".join(skipped),
          "(set RETRAIN = %s to force)" % [MODEL_NAMES[m] for m in skipped])

prof = subprocess.Popen(
    [sys.executable, SRC + "/hpc/scripts/profile_bg.py",
     "--out", LOCAL_OUT + "/profiler.jsonl", "--interval", "2"],
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
t0 = time.time()
try:
    for m in todo:
        print("")
        print("=== TRAINING %s (%s) ===" % (m, MODEL_NAMES[m]))
        subprocess.run(
            [sys.executable, SRC + "/hpc/src/run_pipeline.py",
             "--input",            SRC + "/cleaned_data_merged.csv",
             "--output",           OUT,
             "--checkpoint_dir",   CKPT,
             "--model",            m,
             "--epochs",           str(EPOCHS),
             "--batch_size",       "128",
             "--llama_batch_size", "4"],
            cwd=SRC, check=True)
        new_res = _read_results()
        if MODEL_NAMES[m] not in new_res:
            # The pipeline catches Llama failures internally — surface them.
            log_path = OUT + "/pipeline.log"
            if os.path.isfile(log_path):
                lines = open(log_path, encoding="utf-8").read().splitlines()
                print("")
                print("--- last 50 pipeline.log lines ---")
                print("\\n".join(lines[-50:]))
            raise RuntimeError(
                "Model %s produced no results — see the pipeline.log tail "
                "above for the cause (e.g. 'Llama FAILED: ...'). Fix it and "
                "re-run this cell: trained models are skipped automatically, "
                "so nothing re-trains." % m)
        res = _merge_results(res, new_res)
finally:
    prof.terminate()
    prof.wait(timeout=10)

shutil.copyfile(LOCAL_OUT + "/profiler.jsonl", OUT + "/profiler.jsonl")

print("")
print("Training wall-clock: %.1f min" % ((time.time() - t0) / 60.0))
for name, m in res.items():
    if isinstance(m, dict) and "rmse" in m:
        print("  %-26s RMSE=%.4f m  R2=%.4f" % (name, m["rmse"], m["r2"]))

# Llama is MANDATORY for the paper run — do not let a silent skip through.
if MODELS in ("all", "llama") and "Llama-3.1-8B+LoRA" not in res:
    raise RuntimeError(
        "Llama training is REQUIRED but no Llama results are in results.json. "
        "See the per-model error output above.")
print("Results:", OUT + "/results.json")"""

CELL_PREDICT_DOC = """### [16] PREDICT — forecast exports

The slurm's `--predict` flag was stale; the real interface is
`--mode predict --model {fpt|gbr|llama}` (slurm stage-7 parity is GBR).
Each predict run overwrites `predictions.csv` — this cell copies it away per
model. Note: `--model llama` in predict mode crashes loudly if the HF stack or
token fails (unlike train mode) and re-downloads the base model."""

CELL_PREDICT = """# ----------------------------------------------------------------------------
# [16] PREDICT — slurm stage-7 parity (--mode predict --model gbr).
# ----------------------------------------------------------------------------
import os, shutil, subprocess, sys

SRC  = "/content/imos"
OUT  = "/content/drive/MyDrive/IMOS/outputs"
CKPT = "/content/drive/MyDrive/IMOS/checkpoints"

MODEL = "gbr"          # knob: gbr (paper default) | fpt | llama
subprocess.run(
    [sys.executable, SRC + "/hpc/src/run_pipeline.py",
     "--mode",            "predict",
     "--input",           SRC + "/cleaned_data_merged.csv",
     "--output",          OUT,
     "--checkpoint_dir",  CKPT,
     "--model",           MODEL],
    cwd=SRC, check=True)
shutil.copyfile(OUT + "/predictions.csv", OUT + ("/predictions_%s_mode.csv" % MODEL))
print("")
print("predictions.csv -> %s/predictions_%s_mode.csv" % (OUT, MODEL))"""

CELL_REPORT_DOC = """### [18] REPORT — research report on Drive

Runs `hpc/reporting` in a FRESH subprocess (its ProcessPool must not inherit
this kernel's CUDA context). Uses existing results (`--no-experiment` — it
never retrains); missing artifacts degrade to placeholder figures instead of
crashing. Exit code 1 means some figures failed — read `failed_plots.log`.
Generates PNG (300 DPI) + LaTeX sources for ~100 figures; `main.tex` is
compiled LATER on your machine (no LaTeX needed on Colab)."""

CELL_REPORT = """# ----------------------------------------------------------------------------
# [18] REPORT — slurm stage-8 parity, fresh subprocess, --no-experiment.
# ----------------------------------------------------------------------------
import os, subprocess, sys

SRC = "/content/imos"
r = subprocess.run(
    [sys.executable, "-m", "hpc.reporting.generate_report",
     "--config", SRC + "/config/report_config_colab.yaml",
     "--no-experiment", "--jobs", "6"],
    cwd=SRC, check=False)

log = "/content/drive/MyDrive/IMOS/reports/failed_plots.log"
if os.path.isfile(log) and os.path.getsize(log) > 0:
    print("")
    print("WARNING: some figures failed:")
    print(open(log, encoding="utf-8").read())
else:
    print("")
    print("[OK] Zero failed plots.")
print("Report root: /content/drive/MyDrive/IMOS/reports/  (main.tex, sections/, figures/, tables/)")
if r.returncode != 0:
    print("")
    print("WARNING: generate_report exited non-zero — see failed_plots.log above.")"""

CELL_VERIFY = """# ----------------------------------------------------------------------------
# [19] VERIFY + EXPORT — paper success checklist over the Drive outputs.
# ----------------------------------------------------------------------------
import glob, json, os

OUT  = "/content/drive/MyDrive/IMOS/outputs"
CKPT = "/content/drive/MyDrive/IMOS/checkpoints"
REP  = "/content/drive/MyDrive/IMOS/reports"

res = json.load(open(OUT + "/results.json", encoding="utf-8"))
models = {k for k, v in res.items() if isinstance(v, dict) and "rmse" in v}

checks = []
checks.append(("Persistence + FPT + GBR in results.json",
               {"Persistence", "FastPatchTransformer", "GradientBoosting"} <= models, True))
checks.append(("Llama-3.1-8B+LoRA trained", "Llama-3.1-8B+LoRA" in models, True))
checks.append(("per_station metrics present", "per_station" in res, True))
checks.append(("config block present", "config" in res, True))
for f in ("predictions_FastPatchTransformer.csv",
          "predictions_GradientBoosting.csv", "predictions.csv"):
    checks.append(("outputs/" + f, os.path.isfile(OUT + "/" + f), True))
for f in ("scaler.pkl", "feature_cols.json", "fpt_epoch.pt", "fpt_best.pt",
          "gbr_model.pkl", "feature_importance.csv"):
    checks.append(("checkpoints/" + f, os.path.isfile(CKPT + "/" + f), True))
checks.append(("checkpoints/pllama_best.pt", os.path.isfile(CKPT + "/pllama_best.pt"), False))
checks.append(("outputs/profiler.jsonl", os.path.isfile(OUT + "/profiler.jsonl"), False))
checks.append(("reports/main.tex", os.path.isfile(REP + "/main.tex"), True))
checks.append(("reports/COMPILE_LOCALLY.md", os.path.isfile(REP + "/COMPILE_LOCALLY.md"), True))

n_figs = len(glob.glob(REP + "/figures/*.png"))
print("Figures generated: %d (PNG + .tex pairs under reports/figures/)" % n_figs)
print("")

fails = []
for name, ok, required in checks:
    if ok:
        print("  [OK]    %s" % name)
    elif required:
        print("  [FAIL]  %s" % name)
        fails.append(name)
    else:
        print("  [SKIP]  %s (optional)" % name)

print("")
if fails:
    print("CHECKLIST FAILED (%d): %s" % (len(fails), fails))
    print("Re-run the missing stage (cells 14/16/18) — they are idempotent.")
else:
    print("SUCCESS — the full paper export is on Drive under MyDrive/IMOS/.")
    print("Next: download reports/ and compile main.tex locally (pdflatex x2,")
    print("see reports/COMPILE_LOCALLY.md).")"""


# =============================================================================
# Builder
# =============================================================================

def read_source(rel):
    with open(REPO / rel, "r", encoding="utf-8", newline="") as f:
        text = f.read()
    return text.replace("\r\n", "\n").replace("\r", "\n")


def git_sha():
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                             cwd=str(REPO), capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def resolve_token(args):
    if not args.personal:
        return TOKEN_PLACEHOLDER
    if args.hf_token:
        return args.hf_token
    tok_file = REPO / "scripts" / ".colab_token"
    if tok_file.exists():
        return tok_file.read_text(encoding="utf-8").strip()
    env_tok = os.environ.get("IMOS_HF_TOKEN", "").strip()
    if env_tok:
        return env_tok
    sys.exit("ERROR: --personal requires a token via --hf-token, "
             "scripts/.colab_token, or env IMOS_HF_TOKEN.")


def build(args):
    manifest = writefile_manifest()
    n_files = len(manifest)
    n_lines = 0
    token = resolve_token(args)

    cells = []
    cells.append(nbf.v4.new_markdown_cell(CELL_TITLE))
    cells.append(nbf.v4.new_code_cell(CELL_RUNTIME))
    cells.append(nbf.v4.new_code_cell(CELL_DRIVE))
    cells.append(nbf.v4.new_code_cell(CELL_INSTALL))
    cells.append(nbf.v4.new_code_cell(CELL_ENV.replace(TOKEN_SENTINEL, token)))
    cells.append(nbf.v4.new_code_cell(CELL_TREE))

    blocks = [
        ("### Embedded source — block A: `hpc/src/` (verbatim from the repo)",
         manifest[0:3]),
        ("### Embedded source — block B: `hpc/scripts/` (Colab-adapted pre-flights + profile_bg)",
         manifest[3:7]),
        ("### Embedded source — block C: `hpc/reporting/` (verbatim — the whole reporting system)",
         manifest[7:-1]),
        ("### Embedded source — block D: `config/` (Colab report config)",
         manifest[-1:]),
    ]
    for header, entries in blocks:
        listing = "\n".join("  - `%s`" % e[1] for e in entries)
        cells.append(nbf.v4.new_markdown_cell(header + "\n\n" + listing))
        for src_rel, target in entries:
            content = read_source(src_rel)
            n_lines += content.count("\n") + 1
            cells.append(nbf.v4.new_code_cell("%%writefile " + target + "\n" + content))

    cells.append(nbf.v4.new_code_cell(CELL_ENVCHECK))
    cells.append(nbf.v4.new_code_cell(CELL_SMOKE))
    cells.append(nbf.v4.new_code_cell(CELL_EXTENDED))
    cells.append(nbf.v4.new_markdown_cell(CELL_TRAIN_DOC))
    cells.append(nbf.v4.new_code_cell(CELL_TRAIN))
    cells.append(nbf.v4.new_markdown_cell(CELL_PREDICT_DOC))
    cells.append(nbf.v4.new_code_cell(CELL_PREDICT))
    cells.append(nbf.v4.new_markdown_cell(CELL_REPORT_DOC))
    cells.append(nbf.v4.new_code_cell(CELL_REPORT))
    cells.append(nbf.v4.new_code_cell(CELL_VERIFY))

    title = (cells[0].source
             .replace("__GIT_SHA__", git_sha())
             .replace("__BUILD_DATE__", datetime.date.today().isoformat())
             .replace("__N_FILES__", str(n_files))
             .replace("__N_LINES__", str(n_lines)))
    if args.personal:
        title = ("**⚠️ PERSONAL BUILD — contains the real HF token. "
                 "Do not share outside the team.**\n\n" + title)
    cells[0].source = title

    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
        "colab": {"provenance": []},
    }
    nbf.validate(nb)

    out_path = args.out
    if out_path is None:
        out_path = (REPO / "dist" / "IMOS_pipeline_colab.ipynb") if args.personal \
            else (REPO / "notebooks" / "IMOS_pipeline_colab.ipynb")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, str(out_path))
    print("Wrote %s" % out_path)
    print("  cells: %d | embedded files: %d | embedded lines: %d | token: %s"
          % (len(nb.cells), n_files, n_lines,
             "real" if args.personal else "placeholder"))

    if args.emit_tree:
        tree = Path(args.emit_tree)
        for src_rel, target in manifest:
            dest = tree / target.removeprefix("/content/imos/")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with open(dest, "w", encoding="utf-8", newline="\n") as f:
                f.write(read_source(src_rel))
        print("Emitted %d payloads to %s" % (n_files, tree))


def main():
    ap = argparse.ArgumentParser(description="Assemble IMOS_pipeline_colab.ipynb")
    ap.add_argument("--personal", action="store_true",
                    help="bake the real HF token; write to dist/ (git-ignored)")
    ap.add_argument("--hf-token", default=None,
                    help="HF token for --personal builds")
    ap.add_argument("--out", default=None,
                    help="output path override")
    ap.add_argument("--emit-tree", default=None,
                    help="mirror the embedded payloads to a directory (static verification)")
    args = ap.parse_args()
    build(args)


if __name__ == "__main__":
    main()
