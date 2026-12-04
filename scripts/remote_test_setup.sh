#!/usr/bin/env bash
# Official-13 test setup. Same A6000 image and package pins as the validation run.
set -euo pipefail
cd "$(dirname "$0")/.."
test "$(uname -s)" = Linux
mkdir -p outputs/test-setup data/pointodyssey/raw checkpoints
if [[ ! -x .venv/bin/python ]]; then
  uv venv --python 3.10 .venv
fi
uv pip install --python .venv/bin/python huggingface_hub==0.36.0 numpy==2.2.6
export HF_HOME="$PWD/checkpoints/hf-cache"
if [[ ! -f checkpoints/point4d_final.pt ]]; then
  .venv/bin/python -u scripts/download_checkpoint.py --revision 1ad5ce9a54be2d69697ce5d0f08b05b5f4fdb9b9 \
    > outputs/test-setup/checkpoint.log 2>&1 &
  echo $! > outputs/test-setup/checkpoint.pid
fi
if [[ ! -f data/pointodyssey/raw/test.tar.gz ]]; then
  .venv/bin/python -u - <<'PY' > outputs/test-setup/test-download.log 2>&1 &
from huggingface_hub import hf_hub_download
path = hf_hub_download(
    "aharley/pointodyssey", "test.tar.gz", repo_type="dataset",
    revision="4a2ec9492ca732dc3611adbb2a94248cc2bbe3eb",
    local_dir="data/pointodyssey/raw")
print(path, flush=True)
PY
  echo $! > outputs/test-setup/test.pid
fi
uv pip install --python .venv/bin/python torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv/bin/python opencv-python-headless==4.10.0.84 einops==0.8.1 omegaconf==2.3.0 addict==2.4.0 pillow==11.3.0 pyyaml==6.0.3
if [[ ! -d third_party/Point4D/.git ]]; then
  mkdir -p third_party
  git clone https://github.com/point-4d/Point4D.git third_party/Point4D
  git -C third_party/Point4D checkout --detach 4da8153711a4d37afbdea9cdc789db20ac9d3f4a
fi
uv pip install --python .venv/bin/python --no-deps -e third_party/Point4D -e .
.venv/bin/python - <<'PY'
import torch
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
assert torch.__version__ == "2.6.0+cu124"
print("cuda ready", torch.cuda.get_device_name(0), flush=True)
PY
wait "$(cat outputs/test-setup/checkpoint.pid)"
wait "$(cat outputs/test-setup/test.pid)"
.venv/bin/python -u scripts/extract_test_clips.py
echo SETUP_DONE
.venv/bin/python -u scripts/run_test_batch.py data/pointodyssey/test results/test-13-1000-fixed64-2026-11-30 fixed_64
echo BATCH_DONE
