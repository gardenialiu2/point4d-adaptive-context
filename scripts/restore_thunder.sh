#!/usr/bin/env bash
# Run only inside a fresh project checkout on the approved Linux GPU host.
set -euo pipefail
test "$(uname -s)" = Linux || { echo 'Run on the Thunder GPU host, not the laptop.' >&2; exit 1; }
cd "$(dirname "$0")/.."
test ! -e .venv || { echo 'Refusing to replace an existing environment.' >&2; exit 1; }
mkdir -p outputs/session-2
nvidia-smi > outputs/session-2/nvidia-smi-initial.txt
df -h . > outputs/session-2/storage-initial.txt
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv/bin/python numpy==2.2.6 opencv-python-headless==4.10.0.84 einops==0.8.1 omegaconf==2.3.0 addict==2.4.0 pillow==11.3.0 pyyaml==6.0.3 huggingface_hub==0.36.0
mkdir -p third_party
git clone https://github.com/point-4d/Point4D.git third_party/Point4D
git -C third_party/Point4D checkout --detach 4da8153711a4d37afbdea9cdc789db20ac9d3f4a
uv pip install --python .venv/bin/python --no-deps -e third_party/Point4D -e .
uv pip freeze --python .venv/bin/python > outputs/session-2/requirements-frozen.txt
.venv/bin/python scripts/preflight.py > outputs/session-2/preflight.json
.venv/bin/python - <<'PY'
import torch
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
assert torch.__version__ == '2.6.0+cu124'
print('Pinned CUDA environment verified')
PY
export HF_HOME="$PWD/checkpoints/hf-cache"
.venv/bin/python -u scripts/download_checkpoint.py --revision 1ad5ce9a54be2d69697ce5d0f08b05b5f4fdb9b9
.venv/bin/python -u - <<'PY'
from pathlib import Path
import json,shutil,tarfile
from huggingface_hub import HfApi,hf_hub_download
revision='4a2ec9492ca732dc3611adbb2a94248cc2bbe3eb'
info=HfApi().dataset_info('aharley/pointodyssey',revision=revision,files_metadata=True)
entry=next(x for x in info.siblings if x.rfilename=='sample.tar.gz')
assert entry.size and entry.size < 4*2**30
assert shutil.disk_usage('.').free > entry.size*3
Path('outputs/session-2/dataset-identity.json').write_text(json.dumps({'repository':'aharley/pointodyssey','revision':info.sha,'filename':entry.rfilename,'size_bytes':entry.size},indent=2)+'\n')
p=hf_hub_download('aharley/pointodyssey','sample.tar.gz',repo_type='dataset',revision=revision,local_dir='data/pointodyssey/raw')
root=Path('data/pointodyssey/extracted')
count=0
with tarfile.open(p,'r:gz') as tar:
    for item in tar:
        parts=Path(item.name).parts
        selected=(parts[:2]==('sample','r4_new_f') and
                  ((len(parts)==3 and parts[2] in {'anno.npz','scene_info.json'}) or
                   (len(parts)==4 and parts[2] in {'rgbs','masks'})))
        if not item.isfile() or not selected:
            continue
        target=root.joinpath(*parts)
        target.parent.mkdir(parents=True,exist_ok=True)
        with tar.extractfile(item) as src,target.open('xb') as dst:
            shutil.copyfileobj(src,dst)
        count+=1
print('Selected robot sequence files extracted:',count,flush=True)
PY
.venv/bin/python scripts/prepare_pointodyssey.py --source data/pointodyssey/extracted/sample/r4_new_f --output data/prepared/r4-200-pilot --frames 200 --queries 32
.venv/bin/python - <<'PY'
from pathlib import Path
import hashlib
assert hashlib.sha256(Path('data/prepared/r4-200-pilot/ground_truth.json').read_bytes()).hexdigest() == 'dc3c74191c1d4172ab633e63796b73953d31a3950fca031faf76298da1e29bc3'
print('Recreated ground truth matches original scored pilot exactly')
PY
printf 'RESTORE_COMPLETED\n'
