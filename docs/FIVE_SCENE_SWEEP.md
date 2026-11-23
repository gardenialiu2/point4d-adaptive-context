# Five-scene fixed-context validation sweep

Execution preparation, November 23, 2026. The earlier two-clip results remain unchanged. This new comparison is not complete until the actual GPU records and verified shutdown receipt are written.

User requested five scenes and all fixed lengths, then authorized four GPUs and a $15 total spending cap. Interpret the cap cumulatively, including the earlier conservative $0.392 session estimate. Use 1,000 consecutive frames from the start of each of five newly declared validation sequences, 32 queries, 294×518 input, overlap 8, seed 0, frozen weights and the existing scorer. Contexts are 32, 48, 64, 80, 96 and 128. Each of the 30 settings gets one warmup and three measured repetitions: 90 measured runs if all succeed.

Scene selection is frozen before any prediction error is observed, after archive inventory and scene metadata inspection. Exclude the two pilot families. Preserve all selection, registration and source-byte identities. The final protocol uses deterministic farthest-pixel sampling among initially registered visible/valid points; it does not rank future motion. This is a whole-scene point sample, not the pilot's torso/robot mask protocol. Earlier motion-ranked attempts are retained separately below. Do not pool these scores with the pilot as a matched cohort. The real-data bridge must pass its unchanged initial/all-applicable 2px projection checks before inference.

Run on one separate four-A10080GB Thunder host, base36vCPU/100GB. Price rechecked at $5.96/hour; conservatively budget $5.99/hour including100GB storage. Target deletion within140minutes of creation, including at least20minutes for verified backup and cleanup. At140minutes, the new session plus prior $0.392 is approximately$14.37, below the$15cap. Stop launching work in time to preserve that reserve. No snapshots. Never operate on any pre-existing instance.

Each scene is assigned to one GPU for all six lengths. Four GPU workers run concurrently; one handles two scenes. Set OMP/MKL/OpenBLAS threads to4 per worker to limit CPU contention. Record concurrency and physical GPU UUIDs. Compare each scene against its own same-GPU controls; do not claim the absolute times are isolated single-GPU measurements or pool them with the prior host's times.

The direct frozen upstream tracker is the measurement scope, matching the longer-context diagnostic. This does not replace the separate full-policy runtime-budget protocol. Report equal-scene mean error, summed per-scene median tracking time ratios against fixed48 and fixed64, and maximum peak allocated/reserved memory. Also retain every scene and repetition. An incomplete cohort cannot yield a complete five-scene aggregate. Preserve OOMs/failures and skip larger contexts for only the failed scene. Never shrink the input or replace a failed scene based on its score.

## Workflow

1. `restore_five_scene.sh`: pinned Python3.10/Torch2.6+cu124, upstream and checkpoint only.
2. `discover_pointodyssey_validation.py`: pinned `val.tar.gz` download/hash check, archive inventory and initial RGB/scene-info inspection. No dataset or model files on the laptop/GitHub.
3. Declare five distinct source scene families before inference; extract only the required RGB prefix and annotation/metadata files.
4. `prepare_scene_sweep.py`: corrected registration, source/processed RGB and query hashes, new-only five-scene cohort freeze. Failure stops preparation without silent scene substitution.
5. `run_five_scene_sweep.py --cohort ... --clips ... --execute`: one process per setting, independent failure tracking, saved warmup and all measured costs/predictions. GPU assignment is via `CUDA_VISIBLE_DEVICES`.
6. Back up predictions, logs, metrics, source and provenance; verify archive and file hashes locally before deleting only the recorded task instance. Upload only scripts/tests/docs and small summaries to the authorized branch.

CPU orchestration tests are preparation only. They verify the30-setting grid,90measurement declaration, fixed GPU scene subsets, per-scene failure stopping, duplicate-family rejection and1,000frame output/schedule validation. They are not GPU validation.

## Initial scene selection (one candidate subsequently rejected)

`configs/five-scene-sweep-selection.json` fixes five sequences before inference: `ani14_new_f`, `r1_new_f`, `egobody_3rd`, `cnb_dlab_0215_ego2`, and `scene_recording_20210910_S05_S06_0_ego1`. Every sequence has at least1,000frames in the pinned archive. Initial RGB and available scene metadata were inspected. Alternate `r1` and `d78` viewpoints are excluded; all `d78` variants remain outside this cohort. The family grouping is documented from names/metadata/initial images, not claimed as an official dataset family annotation.

The animal and robot run on GPU0; egobody on GPU1; cnb0215 on GPU2; recording on GPU3. CPU concurrency is explicitly recorded. This assignment is frozen before scoring.

## Registration preflight amendment (before inference)

The first preparation attempt failed on `ani14_new_f`:3of the32motion-ranked initial candidates exceeded the unchanged2px initial reprojection bound (maximum2.396px). No predictions had been generated. Inspection found5,937initial candidates within2px, out of5,980otherwise eligible points. The other four scenes' top32initial errors were below0.43px.

Added an explicit, default-off `initial_projection_filter` option to the corrected importer. This sweep enables it uniformly across all five scenes: require initial reprojection within the existing2px bound before motion ranking, retain exactly32points, and still require the unchanged all-frame p95projection check. No tolerance, resolution, point count, scene identity, or scorer changes. The RGB bridge independently recomputes this eligibility and its rejected count. Original defaults and historical artifacts remain unchanged. The failed log and original attempted output directory are retained; successful preparation must use a new `five-scene-v2` directory and freeze its identities before inference.

## Final pre-inference scene list

The recording candidate failed the unchanged rigid-camera check: the maximum rotation orthogonality residual over the first 1,000 frames was 0.276351, versus the existing 0.005 tolerance. This is not a tracking failure; no predictions had been generated. Its initial selection and failed preparation logs are retained.

Before inference, replace only that rejected input with already visually inspected `ani10_new_f` (1,669 available frames, indoor animal scene). The final five are `ani14_new_f`, `r1_new_f`, `egobody_3rd`, `cnb_dlab_0215_ego2`, and `ani10_new_f`. The replacement uses GPU3; all other assignments stay fixed. The same first 1,000 frames, 32 points, initial 2px registration eligibility and full projection checks apply. Reuse the four previously verified preparations by exact source/GT/manifest hashes and recheck their RGB/query identities. Freeze the final cohort in a new `five-scene-v3` directory. This preflight-based substitution is explicit and does not use model scores.

## Query-sampling protocol revision after diagnostic measurements

The first four fixed32settings completed with finite outputs. The `ani14` motion-ranked sample produced EPE1,564.081 in source-world units with a global scale of596.942. Inspection showed the selected GT coordinates reached3,200.910in absolute magnitude, while raw predictions remained below3.816. Future-motion ranking had preferentially selected extreme off-screen annotation trajectories. These measurements and all partial attempts are retained under `outputs/five-scene-sweep/`, finalized as an interrupted protocol attempt. Do not mix them into the final comparison.

Stop all four recorded GPU process groups and verify they are idle. Revise query selection uniformly for all five scenes to deterministic initial-frame farthest-pixel spatial sampling after initial visibility/validity/bounds/2pxregistration eligibility. No future-motion ranking, no score-based point removal, no new scene substitutions, no tolerance/point-count/resolution/scorer change. Preserve the old source snapshots. Prepare a new `five-scene-spatial` cohort, then rerun all30settings and90measured repetitions into a separate output root.

This amendment followed a diagnostic model result and is explicitly exploratory validation, not a pristine preregistered or held-out benchmark. The final spatial cohort must be frozen before its measurements. The sampling rule remains fixed thereafter; adverse results are retained. A regression test verifies future-motion changes cannot change the selected point IDs.

## Frozen spatial execution

The final spatial cohort passed all five input verifications before launch. Its SHA-256 is `2360fc2e6e24300c3c0b5960bb91009a4b124637927fde854674f0f503cdd7a9`. The spatial protocol is saved in commit `3a02a0cd19b7838a8a1a247a0690ff1a63f99b6a`. All 267 local CPU tests passed; this is not GPU validation.

The final four-GPU launch began at 22:01:23 UTC with an 80-minute execution cap, leaving backup/shutdown time before the 23:51 UTC lifecycle deadline. The execution output root is `outputs/five-scene-spatial-sweep`; the interrupted motion-ranked attempt remains in `outputs/five-scene-sweep`. Per-run source hashes, rather than the dirty checkout's base commit alone, identify the executed implementation.

Before this launch, source-coordinate diagnostics still found an extreme later-frame coordinate in `r1` (maximum absolute magnitude about 929.65; 90th percentile about 4.58). The fixed initial-frame sampler is retained without further tuning. Per-scene results must accompany the pooled error because annotation scale and trajectories can strongly influence an equal-scene mean.

Three single-scene GPU workers finished before GPU0, which handles two scenes. Later GPU0 settings therefore run with less concurrent host activity. Same-GPU controls reduce hardware variation but do not eliminate this timing confound; report tracking runtime as an observed shared-host measurement, not a controlled isolated latency benchmark.

## Completion

All30settings and90measured runs completed. See [final results](FIVE_SCENE_RESULTS.md) and the verified backup/shutdown receipts. Instance2/cznk3ypw is deleted; no resources created by this task remain running.
