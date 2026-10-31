#!/usr/bin/env bash
# ON THE VM: create .venv with CUDA-12.8 torch + pinned deps, then sanity-check GPU and math.
# Usage (from the extracted code dir): bash experiments/kfac_obs/setup_jarvis_vm.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
nvidia-smi
SUDO=$(command -v sudo || true)
command -v tmux >/dev/null || { $SUDO apt-get update -y && $SUDO apt-get install -y tmux; } || echo "tmux install failed; use nohup"
if ! command -v uv >/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python -r experiments/kfac_obs/requirements_jarvis.txt
.venv/bin/python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda,
      "|", torch.cuda.get_device_name(0), "sm", torch.cuda.get_device_capability(0))
x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
print("bf16 matmul ok:", float((x @ x).float().norm()))
PY
.venv/bin/python -m pytest -q tests/test_kfac_obs_structured.py tests/test_timestep_strategies.py
echo "SETUP OK"
