# Annotated development pilot artifacts

`pointodyssey-r4-200-artifacts.tar.gz` is the complete small output backup from the two scored GPU runs. It includes raw predicted tracks (NPZ), Part B prediction exports, scores, run manifests, exact input/query manifests, preparation provenance, checkpoint identity, dependency freeze, setup/execution logs, the declared experiment plan, comparison summary, and a file-by-file SHA256 manifest.

Archive SHA256: `db7bf2b2b88962c7e388c29981f012f7a3ee5196446f44066f352120f7262fc2`. All 42 contained result/metadata files were verified after copying from Thunder. The archive is about 0.8 MB. It contains no API token, SSH private key, model weights, original video/images, or ground-truth dataset.

After extracting, prediction/score directories are `outputs/r4-200-fixed48/` and `outputs/r4-200-fixed64/`. Load predicted tracks using `numpy.load(path, allow_pickle=False)`. `experiment-backup-manifest.json` gives exact bytes and SHA256 for every file. `outputs/real-experiments/comparison.json` records the original ground-truth hash, dataset revision, preparation choices, runtime, memory, and scientific caveats.

To recreate the ground truth and environment, follow `docs/experiment-log/PART_A_START.md`, then run the following ON THE GPU HOST, not on the laptop:

```bash
mkdir -p data/pointodyssey/raw data/pointodyssey/extracted
.venv/bin/python -c 'from huggingface_hub import hf_hub_download; hf_hub_download("aharley/pointodyssey", "sample.tar.gz", repo_type="dataset", revision="4a2ec9492ca732dc3611adbb2a94248cc2bbe3eb", local_dir="data/pointodyssey/raw")'
tar -xzf data/pointodyssey/raw/sample.tar.gz -C data/pointodyssey/extracted sample/r4_new_f/anno.npz sample/r4_new_f/scene_info.json sample/r4_new_f/rgbs sample/r4_new_f/masks
.venv/bin/python scripts/prepare_pointodyssey.py --source data/pointodyssey/extracted/sample/r4_new_f --output data/prepared/r4-200-pilot --frames 200 --queries 32
.venv/bin/python scripts/download_checkpoint.py --revision 1ad5ce9a54be2d69697ce5d0f08b05b5f4fdb9b9
```

The recreated `ground_truth.json` SHA256 must equal `dc3c74191c1d4172ab633e63796b73953d31a3950fca031faf76298da1e29bc3` with the recorded numerical environment. The source annotation hash is recorded separately. Each preparation/run directory must be new. No model training, real shared-state paired run, or held-out policy evaluation is represented by these pilot artifacts.
