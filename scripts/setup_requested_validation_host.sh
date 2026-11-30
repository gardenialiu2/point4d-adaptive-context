#!/usr/bin/env bash
# Environment/data preparation only, on the newly owned and approved Linux host.
# Run from the pinned clean source checkout. This script never starts the sweep.
set -euo pipefail
test "$(uname -s)" = Linux || { echo 'Run on the approved Linux host, not the laptop.' >&2; exit 1; }
cd "$(dirname "$0")/.."
test ! -e .venv || { echo 'Preserving existing environment; use a fresh checkout.' >&2; exit 1; }
test -z "$(git status --porcelain)" || { echo 'Source must be clean and committed.' >&2; exit 1; }
mkdir -p outputs/validation-host-prep
nvidia-smi > outputs/validation-host-prep/nvidia-smi-initial.txt
df -h . > outputs/validation-host-prep/storage-initial.txt
python3 -m venv .venv
.venv/bin/python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
.venv/bin/python -m pip install numpy==2.2.6 opencv-python-headless==4.10.0.84 einops==0.8.1 omegaconf==2.3.0 addict==2.4.0 pillow==11.3.0 pyyaml==6.0.3 huggingface_hub==0.36.0
mkdir -p third_party
test ! -e third_party/Point4D || { echo 'Preserving existing upstream checkout.' >&2; exit 1; }
git clone https://github.com/point-4d/Point4D.git third_party/Point4D
git -C third_party/Point4D checkout --detach 4da8153711a4d37afbdea9cdc789db20ac9d3f4a
.venv/bin/python -m pip install --no-deps -e third_party/Point4D -e .
.venv/bin/python -m pip freeze > outputs/validation-host-prep/requirements-frozen.txt
.venv/bin/python scripts/preflight.py > outputs/validation-host-prep/preflight.json
.venv/bin/python - <<'PY'
import torch
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
assert torch.__version__ == '2.6.0+cu124'
assert torch.cuda.get_device_properties(0).total_memory >= 79*2**30
print('Pinned CUDA environment and 80GB GPU verified')
PY
export HF_HOME="$PWD/data/hf-cache"
.venv/bin/python scripts/prepare_requested_validation_host.py --download
# Generated jobs use python3, so the worker must inherit this exact PATH.
export PATH="$PWD/.venv/bin:$PATH"
test "$(python3 -c 'import sys; print(sys.prefix)')" = "$PWD/.venv"
test -z "$(git status --porcelain)" || { echo 'Preparation introduced untracked source; do not launch.' >&2; exit 1; }
echo 'HOST_PREPARATION_VERIFIED; tracking not started.'
echo 'Launch the detached worker with PATH prefixed by this checkout/.venv/bin.'
