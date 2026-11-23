#!/usr/bin/env bash
# Run only inside a fresh project checkout on the approved Linux GPU host.
set -euo pipefail
test "$(uname -s)" = Linux || { echo 'Run on the Thunder GPU host, not the laptop.' >&2; exit 1; }
cd "$(dirname "$0")/.."
test ! -e .venv || { echo 'Refusing to replace an existing environment.' >&2; exit 1; }
mkdir -p outputs/five-scene-setup
nvidia-smi > outputs/five-scene-setup/nvidia-smi-initial.txt
df -h . > outputs/five-scene-setup/storage-initial.txt
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv/bin/python numpy==2.2.6 opencv-python-headless==4.10.0.84 einops==0.8.1 omegaconf==2.3.0 addict==2.4.0 pillow==11.3.0 pyyaml==6.0.3 huggingface_hub==0.36.0
mkdir -p third_party
git clone https://github.com/point-4d/Point4D.git third_party/Point4D
git -C third_party/Point4D checkout --detach 4da8153711a4d37afbdea9cdc789db20ac9d3f4a
uv pip install --python .venv/bin/python --no-deps -e third_party/Point4D -e .
uv pip freeze --python .venv/bin/python > outputs/five-scene-setup/requirements-frozen.txt
.venv/bin/python scripts/preflight.py > outputs/five-scene-setup/preflight.json
.venv/bin/python - <<'PY'
import torch
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
assert torch.__version__ == '2.6.0+cu124'
print('Pinned CUDA environment verified')
PY
export HF_HOME="$PWD/checkpoints/hf-cache"
.venv/bin/python -u scripts/download_checkpoint.py --revision 1ad5ce9a54be2d69697ce5d0f08b05b5f4fdb9b9
printf 'ENVIRONMENT_RESTORED\n'
