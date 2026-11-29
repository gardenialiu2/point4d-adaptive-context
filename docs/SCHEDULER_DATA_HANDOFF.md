# Vivian: saved-data handoff

Prepared November 29, 2026. G1 (data audit and packaging) is complete. This package supports CPU scoring and feature extraction; no new GPU inference is needed to begin.

## Download the handoff

[Download the portable handoff ZIP](https://drive.google.com/file/d/1TZlUx4fex_aF2IspaUe7ekt0s3g1W1iH/view). Vivian has access through the shared training folder. Verified size: 7,618,253 bytes; SHA-256: `79bd1a32a1f00bbf90f31c861200145d1fffdcb2a3432599a2c61d43cfc8f75c`.

The [committed index and audit](../results/data-handoff-20261129/) document all 122 saved decisions; the ZIP contains the complete member index, original exports, raw download links, and the runnable example. Dataset payloads remain in Drive.

## Start with the real example

Unzip this package and run:

```sh
python3 smoke_check.py
```

The only dependency is NumPy. The script checks the bundled `animal8` boundary against its saved hashes and original six error labels, and prints both scoring-window results. It does not require source RGB video, model weights, the Thunder environment, or the old absolute Mac/Ubuntu paths.

The sample directory contains the six actual candidate tracks, all four completed prefix chunks, their ledger and run/state metadata, and ground-truth annotations. The prefix outputs contain `traj_global`, `pred_local`, `confidence`, and global/model frame IDs. The candidate track files contain `traj`, `conf`, `frame_ids`, and `query_ids`.

## Why 98 and 100 both exist

One training example is a decision boundary, not a frame or a video. The original collection scheduled ten boundaries in each of ten videos: 100 attempts. Two attempts in `ani18_new_f` completed inference but had no valid ground-truth annotations in the original delayed scoring interval. This video's last valid annotation is at frame 821.

| Original boundary | Completed prefix ends | Original scoring interval | Valid point-frame annotations | All-new scoring interval | Valid point-frame annotations |
|---|---:|---|---:|---|---:|
| 18 | 727 | 848–999 | 0 | 728–999 | 3,005 |
| 20 | 807 | 928–999 | 0 | 808–999 | 445 |

They were excluded from the old label export, leaving 98 usable rows. Earlier boundaries 15 and 17 were then collected as replacements, yielding a completed 100-row export. All 98 original valid rows are unchanged in that completed file.

The new all-new-frame scoring interval reaches earlier valid annotations for the two original excluded attempts. They are therefore eligible for rescoring under that target, but still have no delayed-window targets. Do not silently mix these attempts with the replacement rows or treat them as paired old/new examples.

## Choose an explicit cohort before fitting

| Cohort | Count | Membership | Intended use |
|---|---:|---|---|
| `train_original98` | 98 | Original rows with valid delayed targets | First paired target comparison and historical export reproduction |
| `train_replaced100` | 100 | The same 98 plus replacement boundaries 15 and 17 | Completed cohort available for new refits; both targets can use these same 100 |
| `train_original100_all_new_eligible` | 100 | The same 98 plus original boundaries 18 and 20 | Separate all-new-only experiment; cannot be paired with delayed labels for those two rows |
| `validation20` | 20 | Ten boundaries from each of two validation videos | Validation only; unchanged across training cohort choices |

The earlier plan's 98-row control is for a paired comparison, not because the replacement data are missing. The completed 100 is ready if both compared fits use that same cohort and the choice is recorded. Do not concatenate the 98-row and 100-row exports: the 100-row file already contains the 98. The fitted historical model's actual training count must come from its training provenance; the existence of either export alone does not prove which one was used.

`versions.json` lists exact membership by run hash. `index.json` is the full source/member index; `index.csv` is its readable summary. Copies of the three old feature/label exports are under `exports/`. These are the original three-confidence-feature exports, not newly computed six-feature rows.

## Get the full raw data

Existing shared folders, with Vivian's access verified on November 29:

- [Training and replacements](https://drive.google.com/drive/folders/1y-qzyYJwl--Nc5ziA-5AKb0AO7spk7ab)
- [Validation](https://drive.google.com/drive/folders/1vizfjKOBzChkKSXVsPTSdWp19zbL6Qb7)

`download_sources.json` gives verified Drive file IDs/links and expected checksums/sizes for the raw archive parts. Download the 15 `train-audit-*.tar` files and four `val-audit-*.tar` files for the original 98+20 data, plus the two standalone replacement `.tar.gz` files for the completed 100. The two original excluded-attempt archives are available separately for the optional all-new-only cohort.

Verify each downloaded outer TAR against the `sha256` field before unpacking it. The outer TARs contain original boundary `.tar.gz` archives; unpack those into separate per-boundary directories. Match archives by `archive_path`/`archive_sha256` and cases by `run_sha256` or `state_id` in the index. Do not rely on old absolute paths. Keep `train` and `validation` separate.

For each boundary, the index identifies all six track members and hashes, the ground-truth hash, and every completed prefix pass with its frame bounds/hash. Complete raw archives retain all branch pass outputs as well; the small included sample is sufficient to test the scorer/extractor interface before downloading all raw parts.

## Vivian's next work

1. Run the sample smoke check, then pin the scorer and six-feature extractor.
2. Recover features from actual completed-prefix outputs only. Use the current completed chunk and up to two strictly earlier chunks. Overlap disagreement for a history chunk may require the preceding prefix pass; the full index includes all prefix passes. First-chunk/missing-history behavior needs explicit masks.
3. Do not silently fill absent speed/drop/disagreement fields with measured zeros. The raw data are present; these fields still need extraction and definition checks against the `scheduler-improved` implementation.
4. Rescore the same declared cohort under both delayed and all-new targets, preserving frame/query masks and reporting the scale-alignment convention. In the sample, these are 288–999 and 168–999 respectively.
5. Fit the four schedulers on training rows only, with matched model settings. Report CPU validation prediction diagnostics separately from later full-video rollout performance.

No held-out tracking scores or new policy rollouts are included in this handoff. Full-video GPU validation and mixed-history collection remain later phases.

## Reproduce the archive audit

The repository script `scripts/prepare_scheduler_data_handoff.py` audits the restored original collection layout:

```sh
python3 scripts/prepare_scheduler_data_handoff.py --collection-root /path/to/scheduler-restart-20261124 --output /path/to/new-audit
```

This producer validates source hashes, state/GT/query identity, prefix/branch coverage, original labels, and cohort membership. Drive access checks and final packaging are separate publication steps. Reproduced float32-derived labels differed from saved labels by at most 0.000122 m; this check does not establish six-feature correctness or trained-policy performance.
