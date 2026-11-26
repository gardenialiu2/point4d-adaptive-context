# Vivian scheduler code and results review

Reviewed November 26, 2026. Code: `scheduler-improved` at `29b846f974aff4360b9b4291376b5fcbda52a9c3` and its `scheduler-short-menu` successor at `b10aa1031302f51afa4d86af3b9a976872ce6459`. Review ran in an isolated checkout. No collaborator code was changed, GPU rented, model fitted, new Point4D prediction produced, or score recomputed from predictions.

**The new results provide promising exploratory evidence on two test prefixes, with increased runtime and memory. They do not establish the original full-video benefit at fixed48 runtime.** The six-feature runner passes a causal-history check, but it breaks compatibility with the earlier three-feature models. The published tables agree with 40 saved Drive run/score records. Remaining evidence limits should be resolved before treating this as the final experiment.

## Findings in priority order

### P1 Preserve the feature schema when loading older models

[`scheduler.py` lines 26 to 40](https://github.com/gardenialiu2/point4d-adaptive-context/blob/b10aa1031302f51afa4d86af3b9a976872ce6459/src/adaptive_point4d/scheduler.py#L26) expands current features from three to six, while [`load_scheduler` lines 636 to 640](https://github.com/gardenialiu2/point4d-adaptive-context/blob/b10aa1031302f51afa4d86af3b9a976872ce6459/src/adaptive_point4d/scheduler.py#L636) still accepts the same scheduler version `0.3` without a feature-layout check. Loading the original supplied linear model succeeds, then `choose_length` crashes with `ValueError: operands could not be broadcast together with shapes (1,6) (3,)`.

The complete CPU suite confirms the regression: **277 passed, two failed**. Both failing existing tests use the older three-feature model layout. A separate reproduction uses the actual earlier supplied ZIP and a synthetic confidence row, rather than relying only on test fixture assumptions. Old trees can consume the wrong feature positions without a width error: 95 of 100 synthetic probe rows produced different prediction vectors under the new layout. Their chosen lengths did not change under the saved lambda in this probe; no action-change claim is made.

Fix by recording and enforcing the ordered feature schema, including history layout, when saving/loading models. Preserve an explicit legacy path or reject incompatible artifacts before any GPU work. Updating only the tests to use six features would leave the original model-loading bug unresolved. This finding concerns old-model compatibility; it does not by itself invalidate the new six-feature runs.

### P1 Keep the new selection procedure separate from the original objective

The [saved lambda selection](https://github.com/gardenialiu2/point4d-adaptive-context/blob/29b846f974aff4360b9b4291376b5fcbda52a9c3/results/vivian-11-25/lambda_selection.json#L13) explicitly chooses lambda using the lowest error of selected actions on 20 validation boundaries. It does not select using complete validation rollouts subject to the declared runtime budget. All four selected boundary policies also have higher boundary error than fixed48 in that file.

The [new test README](https://github.com/gardenialiu2/point4d-adaptive-context/blob/29b846f974aff4360b9b4291376b5fcbda52a9c3/results/test-2026-11-25/README.txt) correctly labels single-pass, zero-warmup, first-1000-frame testing and the diagnostic third scene. Preserve those labels. The original full-video validation of three-feature models does not validate these new six-feature models. Every new model's reported aggregate runtime is above fixed48 in both evaluated groups; a small overrun is still an overrun under the strict 1.0 rule.

Report the new experiment as an exploratory accuracy/cost comparison, or explicitly amend and validate the final protocol. Do not choose a model or menu using the observed test results and present it as a validation-frozen winner. Running the remaining frames of the same videos would extend coverage, not restore their status as untouched scenes after further tuning.

### P2 Complete execution and artifact provenance

The [test backups](https://drive.google.com/drive/folders/1ota3SNu0RgWQGwuCfqRLpr7VvPwpHcLc) and [occlusion backups](https://drive.google.com/drive/folders/15tSPv7HfEVclbcobQZMJtK7HRlb5MYY5) are accessible. All 40 `run.json` and `score.json` pairs match the GitHub tables for EPE, valid counts, runtime, and peak allocated memory. Within each of the eight videos, all five policies record identical input, query, GT, and manifest hashes, GPU UUID, and checkpoint. There are no missing predictions in the saved scores. All seven checked core source hashes match `29b846f`.

However, all 40 records declare `measurement_phase: exploratory`, `measurement_eligible: false`, and `runner_dirty: true`, with a different recorded checkout commit. The matching core hashes substantially improve source traceability despite that dirty flag. The records still do not fingerprint the loaded scheduler weights or carry a validation-budget freeze receipt. None of the 40 inspected run folders includes the referenced `passes` directory. Stitched predictions, events, and scores exist, but the per-pass predictions needed for a full decision replay were not present there.

These are evidence limits, not proof that the runs are incorrect. Retain them, recover any additional execution/model snapshots and raw passes that exist, and document what can be certified. A model hash calculated now must not be presented as one recorded before execution. This review checked metadata and saved scores; it did not independently recompute tracking errors from prediction and GT arrays.

### P2 Enforce family isolation in future training and evaluation declarations

The saved augmented dataset has 100 train and 20 validation rows, no test rows, and disjoint declared training/validation families. The two supplementary `ani18_new_f` rows lack the new track features and were omitted from fitting, consistently with the saved 118-row selection record. Means and standard deviations of the remaining 98 training rows exactly reproduce the saved linear, MLP, and history-MLP scalers, including history features. This supports the documented training-input scope; it is not a refit or a proof of every fitted weight.

The training API's [`_split_rows`](https://github.com/gardenialiu2/point4d-adaptive-context/blob/b10aa1031302f51afa4d86af3b9a976872ce6459/src/adaptive_point4d/scheduler.py#L470) rejects test rows but accepts a shared family across train and validation in a synthetic guard probe. Add family and pilot checks at this boundary, rather than relying solely on an upstream collector declaration. No actual train/validation family leak was found in the inspected augmented data.

The new occlusion declaration also labels `kg_ego1` and `kg_ego2` as separate families; the existing collector canonicalizes both as `kg`. Treat them as related views until semantic review settles the grouping. Native dataset `train` membership does not itself mean they were used to fit the scheduler. Conversely, their absence from the fit does not make them five independent families. The ranking uses all valid annotation points, including never-visible points; report the actual registered-query occlusion/reappearance statistics when making an occlusion-specific claim.

## What the reported outcomes show

Aggregation below excludes `ani12_new_f`, takes an equal-video mean error, and divides summed policy runtime by summed corresponding fixed48 runtime. These are calculations from the saved summaries, not new accuracy evaluations. Model identities remain separate; none is newly selected using these test numbers.

On the **two 1000-frame test prefixes**, all four policies report lower EPE than fixed48. Linear reports 18.31% lower error with 4.08% more runtime; MLP 16.18% lower with 9.94% more runtime; history MLP 17.13% lower with 7.14% more runtime; history tree 17.77% lower with 1.74% more runtime. The tree's maximum allocated memory is 20.66 GiB versus 14.59 GiB for fixed48, about 42% higher. These are single observations on two scenes, not full-video or significance results.

On the **five high-occlusion videos**, results are mixed. History tree has 2.77% lower equal-video mean error with 6.03% more runtime, winning error on two videos. MLP has 0.36% lower mean error with 7.33% more runtime, winning on four videos. Linear's mean error is 3.92% higher and history MLP's is 7.81% higher. Every learned model is slower in aggregate. This does not support a blanket claim that the scheduler works better on heavily occluded videos.

The new prefix numbers and the older full-video validation numbers use different models, videos, frame extents, and hardware regimes. Their relative percentages are not a controlled feature ablation.

## Checks that passed

An analytic CPU tracker with varying executed lengths verified current confidence from the last completed chunk, up to two strictly earlier chunks in oldest-first order, actual executed lengths, correct padding/presence masks, and expected speed, confidence-drop, and overlap-disagreement values. No GT was used by this fixture. The saved run records also declare `annotations_loaded: false` during inference. Training data is `previous_accepted` only; the separate `standard_pass` group was not mixed in.

The short-menu code restricts the argmin to 32/48/64 without refitting the six-output models. Its unit checks pass, but no separate short-menu outcome was added in its commit. Inherited six-length results must not be relabeled as short-menu results.

## Recommended next work

1. Vivian fixes the model feature-schema compatibility and the two failing tests. Preserve the new six-feature weights and the old artifacts as distinct versions.
2. Consolidate the existing result packet, raw/model snapshots, family declaration, and selection procedure. Recover missing raw passes or record that replay remains incomplete. There is no need to repeat all completed GPU runs merely to write this packet.
3. If continuing with a new menu or model, select it using validation under an explicit runtime rule, then freeze it. Further tuning informed by these observed test scenes requires separate untouched scenes for a fresh held-out claim. Any short-menu GPU experiment begins with validation; its effect is currently unmeasured.

## Reproduction and evidence

The [CPU review script](../results/vivian-review-20261126/reproduce.py) computes all eight descriptive aggregates and runs the explicitly synthetic probes. [review.json](../results/vivian-review-20261126/review.json) stores those results; [test-run.json](../results/vivian-review-20261126/test-run.json) records the full CPU suite; [drive-audit.json](../results/vivian-review-20261126/drive-audit.json) records all 40 run/score metadata comparisons; [training-audit.json](../results/vivian-review-20261126/training-audit.json) records the saved training-feature/scaler checks and links the shared augmented data. No dataset or model weights are copied into these review artifacts.

```sh
git worktree add --detach /tmp/point4d-viv-review-20261126 origin/scheduler-short-menu
cd /tmp/point4d-viv-review-20261126
python3 -m pytest -q
```

From the evaluation branch, with the original supplied ZIP and collector checkout available:

```sh
python3 results/vivian-review-20261126/reproduce.py \
  --repo /tmp/point4d-viv-review-20261126 \
  --collector-repo /tmp/point4d-scheduler-labels \
  --legacy-zip /PATH/TO/scheduler-validation-grid.zip \
  --out /tmp/vivian-review.json
```

The script does not redo the Drive metadata review; its saved evidence contains the exact file URLs for follow-up. This is an engineering review for the students, not a draft of their graded report.
