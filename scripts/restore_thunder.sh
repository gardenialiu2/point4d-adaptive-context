#!/usr/bin/env bash
# Run only inside a fresh project checkout on the approved Linux GPU host.
set -euo pipefail
test "$(uname -s)" = Linux || { echo 'Run on the Thunder GPU host, not the laptop.' >&2; exit 1; }
cd "$(dirname "$0")/.."
test ! -e .venv || { echo 'Refusing to replace an existing environment.' >&2; exit 1; }
mkdir -p outputs/context-restore
nvidia-smi > outputs/context-restore/nvidia-smi-initial.txt
df -h . > outputs/context-restore/storage-initial.txt
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
uv pip install --python .venv/bin/python numpy==2.2.6 opencv-python-headless==4.10.0.84 einops==0.8.1 omegaconf==2.3.0 addict==2.4.0 pillow==11.3.0 pyyaml==6.0.3 huggingface_hub==0.36.0
mkdir -p third_party
git clone https://github.com/point-4d/Point4D.git third_party/Point4D
git -C third_party/Point4D checkout --detach 4da8153711a4d37afbdea9cdc789db20ac9d3f4a
uv pip install --python .venv/bin/python --no-deps -e third_party/Point4D -e .
uv pip freeze --python .venv/bin/python > outputs/context-restore/requirements-frozen.txt
.venv/bin/python scripts/preflight.py > outputs/context-restore/preflight.json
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
Path('outputs/context-restore/dataset-identity.json').write_text(json.dumps({'repository':'aharley/pointodyssey','revision':info.sha,'filename':entry.rfilename,'size_bytes':entry.size},indent=2)+'\n')
p=hf_hub_download('aharley/pointodyssey','sample.tar.gz',repo_type='dataset',revision=revision,local_dir='data/pointodyssey/raw')
root=Path('data/pointodyssey/extracted')
count=0
with tarfile.open(p,'r:gz') as tar:
    for item in tar:
        parts=Path(item.name).parts
        selected=(len(parts) >= 2 and parts[0] == 'sample' and parts[1] in {'r4_new_f', 'scene_d78_0318_3rd'} and
                  ((len(parts)==3 and parts[2] in {'anno.npz','scene_info.json'}) or
                   (len(parts)==4 and parts[2] in {'rgbs','masks'})))
        if not item.isfile() or not selected:
            continue
        target=root.joinpath(*parts)
        target.parent.mkdir(parents=True,exist_ok=True)
        with tar.extractfile(item) as src,target.open('xb') as dst:
            shutil.copyfileobj(src,dst)
        count+=1
print('Selected robot/person sequence files extracted:',count,flush=True)
PY
# Reconstruct the exact frozen development selections for BOTH original clips.
.venv/bin/python - <<'PYRESTORE'
from pathlib import Path
import json, sys, tarfile
sys.path.insert(0, 'scripts')
from prepare_pointodyssey import prepare
from run_context_sweep import ARCHIVE_SHA256, CHECKPOINT_SHA256, sha, verify_inputs
archive = Path('results/two-scenes-threeway/pointodyssey-two-scenes-threeway-artifacts.tar.gz')
assert sha(archive) == ARCHIVE_SHA256
assert sha('checkpoints/point4d_final.pt') == CHECKPOINT_SHA256
with tarfile.open(archive) as tar:
    frozen = json.load(tar.extractfile('outputs/session-3/frozen-clips.json'))
verified = []
for clip in frozen['clips']:
    source = Path('data/pointodyssey/extracted/sample') / clip['source_sequence']
    output = Path(clip['prepared_directory'])
    assert sha(source / 'anno.npz') == clip['preparation']['annotation_sha256']
    prepare(source, output, start=0, frames=200, queries=32,
            color=tuple(clip['mask_color_bgr']), lengths=(32, 48, 64))
    # Absolute paths in runner manifests may change; hash the loaded pixels,
    # query coordinates and IDs against the original fixed64 input instead.
    for name in ('preparation.json', 'ground_truth.json', 'sequence_manifest.json'):
        assert sha(output / name) == clip['prepared_file_sha256'][name], name
    images, uv, ids, frames, info, gt = verify_inputs(output, clip['key'])
    verified.append({'clip': clip['key'], 'input': info,
                     'ground_truth_sha256': sha(output / 'ground_truth.json')})
    del images, uv, ids, frames, info, gt
Path('outputs/context-restore/verified-inputs.json').write_text(
    json.dumps({'checkpoint_sha256': CHECKPOINT_SHA256, 'clips': verified}, indent=2) + '\n')
print('Both original inputs and frozen checkpoint verified')
PYRESTORE
printf 'RESTORE_COMPLETED\n'
