# Vivian final test evaluation handoff

Owner: Vivian. Requested by Gardenia on November 30, 2026.

Run a broad evaluation on the official PointOdyssey test split with frozen
policies, then analyze when occlusion and reappearance change the benefit of
adaptive context. Keep the five already evaluated training-split occlusion
clips as a separate known stress cohort. Preserve the existing results.

The companion [execution specification](../configs/final-test-handoff-20261130.json)
contains the 13 candidate clips, provisional families, known exposure records,
model identities, settings, and metric definitions. It is preparation input,
not a declaration that the cohort or runner is ready for paid execution.

## Message Gardenia can send

Hi Viv — thanks for pushing the November 30 results. Can you prepare and run
the broader final evaluation using the official test split, following this
handoff and its JSON specification?

Use the current comparison settings: history tree with lambda 0, history tree
with runtime lambda 0.05, Fixed 48, and genuine Fixed 64 starting at 64. Keep
the learned settings frozen from validation. Please flag any proposed extra
model/lambda for Gardenia before adding it; use validation evidence for that
decision.

Please inventory all 13 official test candidates, verify scene families and
training/development exposure, and use full clips with the same 32 frozen
queries per clip for every setting. Report the full eligible benchmark and a
separate genuinely untouched-family subset, if one exists. Keep the earlier
1,000-frame results and the five known occlusion stress clips separate.

We also want an occlusion analysis on the actual tracked queries: hidden
fraction, hidden-run duration, and error when points reappear. Please correct
the average-memory reporting to use the saved time-weighted allocator samples;
the current held-out tree averages match weighted chunk peaks instead.

Before the new runs, could you answer these questions in the preparation receipt?

1. Can you push the actual runtime source used for the existing runs? Their
   `run.json` records commit `9a38f099c11efd47e356f8abb3cd0ebf3c336493`, while
   the results branch adds files directly above the scheduler package. Include
   the manual test-selection path and the genuine fixed-64 runner.
2. Where are the complete tracks, chunk results, raw memory samples and run
   metadata for all 28 existing rows? The push includes full held-out tree
   journals/samples for four runs, but only metric summaries for the other 24.
   Please retain/export those existing artifacts so we can correct and analyze
   them without repeating identical inference.
3. Which scene families entered scheduler fitting, lambda selection, or any
   earlier development/testing? Please include the training-row identities and
   confirm the validation-only selection record for the two tree settings.
4. Can you verify the family aliases from dataset metadata, especially the
   dancingroom views, seminar views, `anima5_s`, `cab_e_3rd`, and animal aliases?
   Please identify which families remain untouched rather than assuming that
   an unlisted clip is fresh.

Please finish the CPU preparation and runner checks first, retain failed-input
records, and freeze the run manifest before paid inference. Return per-video
and aggregate error/runtime/average-memory/peak-memory tables, occlusion and
reappearance breakdowns, and backup/deletion receipts. The steps below specify
the details.

## 1. Reuse the completed work

- Validation: [all 76 runs and 38 settings](../results/validation-lambda-sweep-2026-11-29/README.md).
- Existing test/stress report: [Vivian commit d59e2a8](https://github.com/gardenialiu2/point4d-adaptive-context/blob/d59e2a80175a1e080f07a45f2425bae9bdcfd91c/results/2026-11-30/README.md).
- The all-new scheduler file matches validation byte for byte: SHA256
  `3b41ba1e0a498161ed045ae5fbe70bc4c09b0ff495cdbcef74c2b18546ab3ba3`.
- Keep one measured pass, seed 0, and zero separate warmups. Do not refit the
  models or repeat the entire validation lambda sweep for the final test.

The existing held-out pair used the first 1,000 frames on L40; the five stress
clips used full videos on H100. Those are different extents/devices from the
new full-test benchmark. A full-video run is a new measurement, not a duplicate
of its old 1,000-frame run. Do not insert the old prefix rows into a full-video
aggregate or silently overwrite them.

## 2. Freeze the official test cohort on CPU

The pinned annotation inventory lists 13 test clips, totaling 29,799 frames.
Its current aliases produce eight provisional family groups; metadata may
merge or split these. Read the full list in the JSON specification.

Join every candidate against the actual scheduler-training rows and the full
exposure register, including related views. Known records already include
dancingroom, seminar, animal12, animal14 and egobody exposure. Unlisted clips
are not automatically untouched.

Publish eligibility and exclusion reasons for every candidate. Report the
eligible official-test cohort as benchmark coverage, with previous exposure
clearly labeled. Separately report genuinely untouched, training-disjoint
families if any survive the full audit. Do not describe 13 clips as 13 fresh
independent scenes. If too few untouched families remain, state that limit;
do not manufacture a larger test set by relabeling training clips.

Use full videos, stride 1, 294 × 518 input, overlap 8, and the existing
deterministic 32-query selection. Every setting on a clip must use identical
frame IDs, query IDs, RGB and ground-truth identities. Retain strict projection
and input checks. Freeze exclusions/replacement order before tracking scores;
never replace a clip because a method performs poorly.

Existing preparation entry points are:

```sh
python scripts/import_pointodyssey.py --help
python scripts/prepare_pointodyssey_inputs.py prepare --help
python scripts/prepare_redesign_inputs.py --help
```

`import_pointodyssey.py` needs explicit `--split test --max-frames 0
--frame-stride 1 --max-points 32 --lengths 32 48 64 80 96 128` for this scope.
Its default frame limit is not full video. Use the RGB bridge after importing
and record annotation, manifest, query and decoded-input hashes.

## 3. Freeze policies and verify the runner before launch

Use these four comparison settings across every eligible clip:

- `fixed_48`: requests 48 from the first pass onward.
- `fixed_64_true_start64`: requests 64 from the first pass onward; terminal
  chunks may be shorter. Keep this distinct from the validation control that
  began with 48.
- `history_tree-zero-0p0`: the supplied all-new history tree, lambda 0.
- `history_tree-runtime_table-0p05`: the same model, runtime lambda 0.05
  meters per training-mean second, using the unchanged training runtime table.

Both learned policies retain the four-fixed-48 startup protocol and the
32/48/64/80/96/128 menu. Freeze policy/model hashes and an explicit human
selection receipt tied to the validation report. There is no automatic
1×/1.25×/1.5× runtime qualification requirement.

Two existing-code details need verification or CPU fixes:

1. The validation branch's `validate_test_deployment` still requires the old
   budget-based selection receipt, while the supplied rollout menus are
   validation candidates. Support a hash-checked manual selection receipt for
   this comparison. Do not invoke the rejected primary-budget selector,
   fabricate a legacy receipt, disable validation guards, or use
   `--allow-untuned` to bypass the mismatch.
2. Its six-length `fixed_64` path begins with 48. Publish and verify the actual
   constant-64 implementation used for the new fixed references. A CPU schedule
   check must show first requested length 64 and subsequent requested lengths
   64; verify this again in the real run ledger.

The example below uses existing CLI flags **after** those checks pass and a
real, frozen test policy file has been produced:

```sh
python scripts/run_policy.py \
  --manifest "$POINT4D_PREPARED/inputs/runner_manifest.json" \
  --sequence-manifest "$POINT4D_PREPARED/imported/sequence_manifest.json" \
  --policy learned_direct \
  --policy-config "$POINT4D_FROZEN/history_tree-runtime_table-0p05.json" \
  --measurement-protocol configs/final-test-single-pass-protocol-20261130.json \
  --repeat-id 0 --seed 0 --warmup-runs 0 \
  --config-id history_tree-runtime_table-0p05 \
  --output "$POINT4D_RUN_OUTPUT"
```

Set the three task-specific path variables to real prepared/frozen/new output
locations. Verify the measurement-protocol hash against the final frozen manifest;
the supplied JSON declares the one-pass, zero-warmup protocol. The companion handoff
JSON itself is not a `run_policy.py` policy file or a measurement protocol.

## 4. Measure occlusion on the actual evaluation queries

Use annotations offline for analysis and cohort description; the deployed
scheduler continues to use only its allowed current/past features.

For each frozen query, calculate valid-but-hidden frames divided by valid
frames, hidden-run durations, and valid hidden-to-visible returns. Summarize
video severity by the median query hidden fraction. Proposed bins are low
0–25%, medium >25–50%, and high >50%; finalize these from annotation-only
coverage before opening new tracking scores, and retain the continuous values.
Do not reuse the old all-annotation-point ranks as the 32-query severity score.

Follow `occlusion-v1`: invalid observations break runs; returns require
consecutive source frames. Use duration bins 1–32, 33–64, 65–128 and >128
frames, with a separate no-occlusion category. Record disappearances with no
observed return and clip-truncated events separately. Where metadata supports
it, separate physical occlusion from leaving the image; otherwise label the
quantity valid-but-not-visible.

Report visible error, hidden error, and error in the first eight frames
beginning at each return, using valid observations in that fixed interval.
Do not extend the interval to gather eight later valid frames. Retain unique
event counts and scored-frame counts separately. Use the frozen full-video
scale/scoring convention rather than refitting scale independently per event.

### Test the context-length explanation

An illustrative point is visible at frames 0–23, hidden at 24–63, and visible
again at 64. A candidate spanning 0–47 ends during the gap; one spanning 0–95
includes observations on both sides. Point4D can still chain through a hidden
boundary using its 3D query and retained appearance descriptor, so this is a
potential benefit of longer context, not a guarantee that a short window fails.
[Point4D method and limitations](https://arxiv.org/html/2609.09145v1).

For every reappearance, join the actual pass windows and record whether the
chosen candidate includes pre-gap visibility and the return. Also record
whether 48 frames from that same candidate start would reach the return.
Separate cases where a longer candidate adds the return from cases where both
windows, neither window, or no observed window can include it. Relate these
labels to post-return error, chosen lengths, runtime and memory.

Different deployed policies reach different states and boundaries. These
event comparisons support a descriptive mechanism analysis; a causal claim
about length alone would require a separate same-state paired diagnostic on
validation data. Such extra branch collection is not required for this final
benchmark. Very long gaps with no return inside any candidate need their own
category; more hidden frames do not automatically justify the longest action.

## 5. Correct average memory and keep timing comparable

The four committed held-out tree rows' reported averages exactly match
runtime-weighted chunk peaks. They differ from their raw sampled time averages.
For example, dancingroom/runtime-lambda-0.05 reports 14.457 GiB while its
sampled execution average is 9.762 GiB. Its samples reproduce that lower value.

Use the existing implementation and recorded execution bounds:

```python
from adaptive_point4d.memory_sampling import weighted_memory

memory = weighted_memory(
    samples,
    (run["costs"]["execution_window_start_s"],
     run["costs"]["execution_window_end_s"]),
)
average_allocated_gib = memory["time_average_allocated_bytes"] / 2**30
average_reserved_gib = memory["time_average_reserved_bytes"] / 2**30
peak_allocated_gib = run["costs"]["peak_cuda_allocated_bytes"] / 2**30
```

Across videos, weight sampled averages by measured execution duration. Keep
allocated and reserved usage separate. Peak is the maximum allocator peak on
one policy GPU, not a sum across concurrent GPUs. If historical samples are
unavailable, label their true average unavailable; do not substitute averaged
chunk peaks or infer it from another clip.

Run all four settings for a video on the same physical GPU UUID and software
stack. With parallel GPUs, assign complete videos to devices. Use one GPU type
for the new comparison and record device UUIDs. Existing L40/H100/A100 absolute
times remain separate. Include policy decisions/state handling in runtime;
exclude model loading, input preparation and final export, matching the frozen
scope. Record cold-start effects because this is a single pass without warmup.

## 6. Return the report and complete resource cleanup

Deliver per-video CSV/JSON with EPE, measured runtime, sampled average
allocated/reserved memory, peak memory, device, lengths, failures and coverage.
Include equal-video benchmark means, family-balanced error summaries, total
video work, paired ratios, severity/duration subgroup results, and unique
reappearance metrics. Show video/family/event counts for every subgroup.
Estimate uncertainty at the scene-family level; camera views and thousands of
query-frame observations do not supply thousands of independent scenes.

Retain the frozen cohort, exposure audit, manual selection receipt, source/
model/input/protocol hashes, raw predictions, events, pass metadata and memory
samples. Existing reused rows need matching provenance and scope.

Prepare the complete new batch before paid launch. At four settings, the
current 13-clip candidate pool implies at most 52 full-video jobs before
eligibility exclusions; estimate cost from actual prepared frame counts.
Record a new task-owned resource cap and absolute shutdown deadline. The old
validation owner IDs, $15 batch cap and November 29 cutoff are historical, not
an unbounded authorization for a new study. Routine commands need no extra
approval step under Gardenia's standing instruction.

Verify off-host backup/readback and exact task-owned deletion controls before
launch. Use a fresh owner declaration; do not point the old validation worker
at new instances or reuse its IDs/deadlines. Download and hash-verify final
artifacts before deletion, retain an off-host fallback, and verify instance
absence afterward. Preserve unrelated instances and Vivian's existing files.

This handoff creates no new GPU jobs and sends no message to Vivian.
