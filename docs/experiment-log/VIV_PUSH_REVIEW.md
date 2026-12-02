# Review of Vivian's November 20 push

Reviewed November 21, 2026. Branch: `part-b/evaluate-baselines`, head `86e989b`. Its two new commits after our shared `c5e8c28` base are `01d1d94` (PointOdyssey importer and report files) and `86e989b` (cost-aware plan). Main is still `7241331`.

The review used an isolated detached checkout. Vivian's source, our existing implementation, main and all stored experiment outputs were left unchanged. Her branch's existing suite passed **128 tests in 6.46 seconds**. Additional tiny synthetic-input reproductions uncovered issues those tests do not cover. No real dataset/weights were downloaded, no penalty or policy was fitted, and no GPU was started.

## Useful progress

The [new cost-aware plan](https://github.com/gardenialiu2/point4d-adaptive-context/blob/86e989bb9af0eba1313b580887edcc5db8a016e6/docs/SCHEDULER_NEXT.md) correctly records that an accuracy-only classifier is unsupported by the six constant 64 labels. It keeps the robot/person clips in development, chooses any penalty on future validation scenes, leaves test scenes untouched until freezing, and requires fixed/adaptive rollouts through one runner. It also assigns Gardenia the next scene-family proposal and execution, with Vivian reviewing splits and owning the selection rule.

This is a planning update plus an importer. It does not yet include an executable memory-penalty labeler, chosen penalty/config, trainer, learned loader or real validation/test manifests.

## Resolve the cost objective before another paid batch

**Video peak memory is a maximum, not a sum of per-boundary peaks.** Once a rollout has used 64, later choosing 32 cannot undo that video's peak. A local label based on `error + weight × candidate_peak` is therefore a surrogate unless the plan defines how it relates to the full-video objective. The [rule and rollout steps](https://github.com/gardenialiu2/point4d-adaptive-context/blob/86e989bb9af0eba1313b580887edcc5db8a016e6/docs/SCHEDULER_NEXT.md#L19-L23) need to specify one of: a hard memory constraint, an objective including the running maximum, or an explicitly named local/average-memory proxy. A runtime/compute objective is another option, consistent with the original project question. No option or weight was selected by this review.

**Use the matching measurement scope.** In the first saved robot triple, the 32 candidate peaks at 11.551 GiB, but its fixed 48 continuation and shared prefix reach 14.587 GiB. The whole 32 branch consequently has the same peak as the 48 branch; 64 reaches 17.624 GiB. These stateful-collector measurements differ from the 17.5/23.5/29.5 GiB whole-fixed-baseline figures quoted in the new plan. Specify candidate-only, continuation-inclusive or full deployed-policy cost; allocated versus reserved memory; and the weight's units. Inspect/extend must include the 48 peek, even when 32 is selected afterward. See [measured evidence](../../results/viv-review-86e989b/review-evidence.json) and the [original summary](../../results/two-scenes-threeway/pointodyssey-two-scenes-threeway-summary.json).

## Importer blockers for raw PointOdyssey inputs

1. **P1 — Camera coordinates are declared without conversion.** [Lines 146–154](https://github.com/gardenialiu2/point4d-adaptive-context/blob/86e989bb9af0eba1313b580887edcc5db8a016e6/src/adaptive_point4d/pointodyssey.py#L146-L154) copy raw `trajs_3d` while declaring `frame0_camera`. For the world-space PointOdyssey files used by this project, the first camera extrinsic must be applied. Reproduction: world point `[10,0,2]` with camera translation `[-10,0,0]` exports `[10,0,2]` instead of `[0,0,2]`. The caveat in `occlusion_note.json` does not prevent invalid scoring. Require/transform the source coordinate convention, or explicitly reject unsupported input.
2. **P1 — Query pixels can refer to the wrong location or time.** [Lines 165–170](https://github.com/gardenialiu2/point4d-adaptive-context/blob/86e989bb9af0eba1313b580887edcc5db8a016e6/src/adaptive_point4d/pointodyssey.py#L165-L170) declare 294×518, while [lines 223–236](https://github.com/gardenialiu2/point4d-adaptive-context/blob/86e989bb9af0eba1313b580887edcc5db8a016e6/src/adaptive_point4d/pointodyssey.py#L223-L236) copy original pixels and may substitute a later frame's first finite pixel. An original 960×540 pixel `[300,200]` passes manifest bounds checks unchanged, although the resized coordinate is `[161.875,108.889]`. A frame-zero invalid/invisible point can also receive its frame-one pixel while the manifest starts at zero. Require initial visibility/validity, use that frame's pixel, rescale with the actual source dimensions, and fail if usable initial coordinates are missing; do not substitute `(0,0)`.
3. **P2 — Existing frozen outputs can be overwritten.** [Lines 207–219](https://github.com/gardenialiu2/point4d-adaptive-context/blob/86e989bb9af0eba1313b580887edcc5db8a016e6/src/adaptive_point4d/pointodyssey.py#L207-L219) accept an existing directory and rewrite all three JSON files. Reproduction changes an existing sequence from `one` to `two` without a refusal. Require a new output directory or a deliberate overwrite option.
4. **Integration gap — No three-way opt-in.** [Lines 157–178](https://github.com/gardenialiu2/point4d-adaptive-context/blob/86e989bb9af0eba1313b580887edcc5db8a016e6/src/adaptive_point4d/pointodyssey.py#L157-L178) use the legacy defaults `0.1/[48,64]`; the CLI cannot request `0.2/[32,48,64]`. Preserving defaults is appropriate, but an explicit three-way option is necessary for the current triple collector. This does not mean the legacy contract itself is broken.

The checked preparation path in `scripts/prepare_pointodyssey.py` already reads source images, transforms world coordinates, rescales queries and checks projection. Reuse those validated conventions when correcting the generalized importer. Highest-motion sampling is explicitly a motion group, not a verified single object. Occlusion duration alone also does not establish that reappearance is visible only to 64 at a particular boundary; keep duration tags descriptive or verify boundary-relative evidence before using that claim.

## Integration and report status

The branches diverged after `c5e8c28`. Vivian's branch does not yet contain our later two-scene raw archive, audited summary, figures or `VIV_HANDOFF.md`; those remain on `part-a/three-way-prep`. Bring both histories together on a separate integration branch before treating either as the full current project. No merge or force-push was performed here.

GitHub's [report/main.tex](https://github.com/gardenialiu2/point4d-adaptive-context/blob/86e989bb9af0eba1313b580887edcc5db8a016e6/report/main.tex#L65-L95) still has method/results placeholders and the earlier 48/64 table with blank measurements. The AI record mentions Overleaf edits, which were not inspected by this review; do not assume the GitHub LaTeX copy contains those updates. The report text/citations were not rewritten or subjected to a complete literature review.

## Next actions

1. Resolve objective scope, memory accounting and validation-selection rule in writing. Keep the current clips out of penalty tuning.
2. Correct the importer and add regression coverage for real-format coordinate/pixel/query semantics and existing-output refusal; add the explicit three-way contract option.
3. Integrate the two branches while preserving both histories and all result artifacts.
4. Gardenia can propose independent scene families and frozen frame/query selection on CPU; Vivian reviews train/validation/test assignments. Prepare the expanded policy verification harness and supplied selector interface before requesting a new GPU budget.

Reproduction: [script](../../results/viv-review-86e989b/reproduce_importer.py), [observed output](../../results/viv-review-86e989b/importer-reproduction.json). Run the script from Vivian's isolated checkout with `PYTHONPATH=src python3 /path/to/reproduce_importer.py`. It creates and removes only tiny synthetic NPZ/JSON files in a temporary directory.
