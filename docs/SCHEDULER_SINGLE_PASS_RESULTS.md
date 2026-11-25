# Validation result: no learned setting meets the primary runtime budget

All 20 supplied pretrained settings now have full-video validation outcomes.
Under the agreed 1.0x fixed48 runtime budget, none is eligible. No primary
learned policy was selected, so the held-out test stage was not run. No test
tracking scores were opened or used for selection.

The fastest setting was history_tree-lambda-0.05: 1.0274766x its matched fixed48
runtime, with 2.1122% higher mean validation 3D EPE. The lowest-error eligible
setting at both predeclared secondary budgets, 1.25x and 1.5x, was:

`scheduler-validation-grid/linear-lambda-0.01/policy.json`

Its total validation runtime was 231.6926 seconds versus 215.6448 seconds for
its paired fixed48 references: 1.0744175x. Mean video EPE was 11.831873 versus
11.858295, a 0.2228% reduction. Peak allocated GPU memory was 29.7729 GiB versus
14.5869 GiB. Memory was reported separately and did not select the setting.
This small single-pass validation difference is not an established adaptive
improvement or a held-out test result.

## Artifacts

- [Shared download index](https://drive.google.com/file/d/1el6szVI2jr2BWxT3kpHT1yy_N68nIy_G/view)
- [20-setting validation table](../results/scheduler-single-pass-validation-20261125.csv)
- [40 per-video comparisons and source hashes](../results/scheduler-single-pass-validation-per-video-20261125.csv)
- [Machine-readable summary](../results/scheduler-single-pass-result-20261125.json)
- [Runtime/error figure](../results/scheduler-single-pass-validation-20261125.png)
- [Full immutable freeze and paired provenance](https://drive.google.com/file/d/1ycyYdwaw5BevvFp6hhUiI3PzB6DMKduq/view)
- [New raw results, source manifests, costs and execution logs](https://drive.google.com/file/d/1oSbKs_s_jU7neqH0obtfpMtepelcSAVQ/view)

The new raw ZIP is 66900073 bytes. Its SHA256 is
938f0752d71ce43e2897e2ba0e7e89ea754bf633926267198d8d6467b703f082.
The index also links the older raw archives used by the reused rows. These
files were shared individually with vivianhui@college.harvard.edu; a new
folder-level permission grant is not claimed.

## Actual execution

Validation used ani1_new_f (1439 frames) and ani16_new_ (1515 frames), with the
same frozen frames, 32 query identities and scoring contracts across policies.
Error is the unweighted mean of the two video EPEs using the existing scorer's
default whole-video scale convention. Eleven new Point4D rollouts completed,
with zero failures, zero new full-video warmups and zero automatic repeats.
Thirty-one earlier learned-setting/video outcomes were reused after checking
raw journals, causal actions, state chains, predictions, costs and recomputed
scores. All 66 historical completed attempts and the historical failed attempt
remain retained; extras were not silently erased.

Saved runs were chosen by earliest start time among eligible successful runs,
not by minimum error or runtime. Each candidate/reference video pair matches
its CUDA device, input/query/GT/scoring identities, checkpoint, core sources
and warmup regime. Historical warmed runs use historical warmed references;
new cold runs use new cold references. Different pairs may use different
matched devices of the same class. A setting's runtime budget compares the sum
of its actual two video runtimes with the sum of its paired reference runtimes.
Single-pass timing has uncertainty; no significance or repeated-run precision
claim is made.

The secondary linear policy executed 54 accepted chunks on ani16_new_ and 37
on ani1_new_f. Requested lengths were mostly32, with some48/96/128; terminal
chunks were truncated to the remaining frames. Actual requested and executed
length counts are provided in the shared index. Thus the policy changes its
length choices, but this run does not demonstrate a useful 1.0x-budget benefit.

Measured execution used runner commit 3f42469, upstream Point4D commit
4da8153711a4d37afbdea9cdc789db20ac9d3f4a, and the supplied ZIP with SHA256
e393a72362f258133d07a7f761bceb3f94b087be0dd715f2cf5dafbb0a9e67b5. Models were
not refit. The runner includes the documented causal-history correction:
current confidence from the most recently completed accepted chunk, plus up
to two strictly earlier accepted chunks, oldest first, with executed lengths.

The prepared test inputs remain unchanged. ani12_new_f remains diagnostic-only.
No primary test setting was invented when the primary feasible set was empty.
Both secondary choices were frozen without reading any test tracking score.

## Shutdown and follow-up

Owned GPU instances hmne65rd and zj3el31v were deleted automatically after
checksummed off-host backups. Thunder subsequently reported no instances.
Estimated incremental restart spend was $1.91; estimated combined prior
collection/evaluation/restart spend was $41.78. These are estimates, exclude
other projects and snapshot storage, and are not an invoice. The prepared
restart snapshot remains available with separate storage billing.

The strict-budget result can be reported as a negative result with fixed48
retained. Evaluating the already-frozen secondary policy would require choosing
the relaxed budget before seeing test numbers, then only six single-pass test
runs. No validation rerun or model refit is needed for that comparison.

To improve the scheduler itself, first audit existing error predictions and
measured runtime per advanced frame on training/development data. Its current
action rule penalizes memory while the external objective constrains runtime;
those costs are not interchangeable. A runtime-aware chooser can initially
reuse the trained error predictors, but its benefit is unproven. Predictor
retraining is justified only if the saved-data diagnosis shows a need. No new
GPU run or such policy change was made as part of this result.
