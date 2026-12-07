#!/usr/bin/env bash
# setup_wsl2.sh — pinned environment for the local RTX 5090 round (WSL2 Ubuntu).
#
# Usage (inside WSL2):
#   bash scripts/setup_wsl2.sh
#
# Prereqs: NVIDIA Windows driver >= 570 (Blackwell); `wsl --update`; Ubuntu-24.04.
# WSL2 gets CUDA from the Windows driver; the pip cu128 wheels bundle the CUDA
# runtime, so no system CUDA install is expected.
set -euo pipefail

VENV="${HOME}/imos_wave/venv"
python3 -m venv "$VENV"
source "$VENV/bin/activate"
pip install --upgrade pip

# torch with CUDA 12.8 (sm_120 support starts at 2.7; 2.8 is the stable pick)
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128

# transformers >=4.51 needed for Qwen3, >=4.50 Gemma3, >=4.47 Ministral3;
# <6 keeps the code's tested v4/v5 dtype= / torch_dtype= fallback range.
pip install "transformers>=4.52,<6" "peft>=0.14" "accelerate>=1.0" \
            "bitsandbytes>=0.47" "huggingface_hub>=0.30" tokenizers safetensors
pip install "numpy>=1.24,<3" pandas scipy matplotlib seaborn scikit-learn \
            statsmodels pyyaml psutil joblib

echo "== verifying the stack =="
python - <<'EOF'
import torch
print("torch", torch.__version__, "| cuda", torch.version.cuda,
      "| device", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "NONE")
assert torch.cuda.is_available(), "CUDA not visible in WSL2"
assert torch.cuda.get_device_capability()[0] >= 12, "need sm_120 GPU"

import bitsandbytes as bnb
print("bitsandbytes", bnb.__version__)
# earliest sm_120 / NF4 catch. The 4-bit weight is frozen by design (as in
# QLoRA), so the input carries requires_grad and must receive the gradient.
x = torch.randn(16, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
lin = bnb.nn.Linear4bit(64, 32, bias=False, compute_dtype=torch.bfloat16).cuda()
y = lin(x)
y.float().mean().backward()
assert x.grad is not None, "4-bit matmul did not pass gradients to its input"
print("Linear4bit fwd+bwd OK", tuple(y.shape))
EOF

echo "== setup OK; next: 'hf auth login' (huggingface_hub>=1.0), then scripts/fetch_bundle.sh =="
