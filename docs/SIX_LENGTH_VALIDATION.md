# Six-length validation workflow

The integration branch adds the runtime objective, all nine comparison policies,
and validation preparation/selection. It does not change collection or require
restarting its GPUs. Existing exported pass ledgers already contain the required
timings. Real validation remains pending completed labels and trained models.

## Decision rule and comparisons

`learned_direct` minimizes predicted 3D error in metres plus
`lambda_m_per_second * runtime_s[length]`. The frozen runtime table is the median
candidate-pass time for each length from **training** rows only. Continuation
costs and validation/test timings do not enter calibration. This table estimates
the next pass; it is not a guarantee of whole-video speed. GPU memory is reported
and checked for feasibility, never added to the deployment score.

Version 0.3 runs support fixed_32/48/64/80/96/128, random_sixway_direct,
confidence_sixway_direct, and learned_direct. All start with a 48-frame chunk,
keep overlap eight, and use the same runner and measurement callbacks. Confidence
uses five ordered thresholds to choose among six lengths; lower confidence buys
more context. History features exclude the current chunk, matching collection.
Version 0.1/0.2 execution remains unchanged.

## After collection completes

Run preparation where the final execution paths are known. Generated commands
contain absolute paths; prepare again in a new output directory on the GPU host
if transferring the checkout and data. Keep the running collector checkout
unchanged. Validation requires a clean committed integration checkout.

1. Train only causal `previous_accepted` rows, with zero penalty:

```sh
python scripts/train_scheduler.py --rows data/scheduler/rows.json \
  --out outputs/scheduler --lambda 0
```

The CLI rejects any test rows, filters out standard_pass rows, and records the
input-file hash. `selected_model` remains null. Label-MSE rankings are diagnostic
only. A failed action-variation evidence gate stops deployment; do not override
it to claim a measured model.

2. Enumerate all validation candidates before looking at rollout scores:

```sh
python scripts/prepare_scheduler_validation.py \
  --rows data/scheduler/rows.json \
  --scheduler outputs/scheduler/previous_accepted/scheduler.json \
  --output outputs/validation-candidates
```

Defaults are four models crossed with runtime lambdas 0, 0.001, 0.01, 0.1 m/s;
three confidence threshold sets derived from training confidence quantiles;
six fixed baselines; and one seeded random baseline. This makes 26 configurations.
`--lambdas` can declare another grid **before** validation. The checkpoint copy,
runtime calibration and configs are hash-bound. Synthetic preparation is only
for CPU tests and is refused by research batch preparation/execution.

3. Use the existing frozen study format (all train/val/test families, imported
as explicit v0.3 six-length manifests). If needed, `scripts/freeze_study.py
--prepared-inputs ... --output data/scheduler/study.json` derives it from prepared
RGB bridge directories without scoring the test set. Do not change the agreed
families, frames or queries. Prepare commands:

```sh
python scripts/prepare_policy_batch.py \
  --study data/scheduler/study.json \
  --protocol configs/policy_measurement_protocol.json \
  --candidates outputs/validation-candidates/candidates.json \
  --output outputs/validation-plan --runs-root outputs/validation-runs
```

The plan includes validation videos only, fixed128 smoke commands, three measured
repetitions with a same-policy warmup each, scoring commands, auditing and final
selection. With two validation videos the default grid costs **156 measured
rollouts plus 156 warmups**, in addition to smoke checks. Estimate from one smoke
run before launching the full grid. No preparation command launches a GPU.
Use the same GPU/hardware identity and checkpoint for compared runs, as enforced
by the existing raw-artifact auditor. The fixed128 smoke is a production-runner
execution check; it is not an independent numerical baseline reproduction test.

4. After every planned validation run and score exists:

```sh
python scripts/freeze_scheduler_validation.py \
  --plan outputs/validation-plan/validation-plan.json \
  --runs-index outputs/validation-plan/runs-index.json \
  --output outputs/validation-frozen
```

This audits actual raw arrays, warmups, hashes, input identities, costs and scores
before invoking the existing budget selector. It chooses lowest mean video EPE
under 1.0x fixed48 runtime, retaining 1.25x and 1.5x results. Full-video wall time
uses the median of three repetitions per video, summed across videos. Fixed48
remains an eligible fallback. Neither label-MSE nor test results choose settings.

Outputs include the immutable selection receipt and `deployment.json`, the
overall selected policy config, the best primary-budget-qualified learned config
when one exists, and the lowest-error feasible validation confidence config.
Frozen configs bind the receipt hash and original validation config hash. If no
learned candidate meets the primary budget, this is recorded explicitly; no
learned winner is fabricated. Resolve that declared outcome before any test run.

## Verification and limits

Verified locally: the full suite passed **307 tests** (three dependency
deprecation warnings). After the final change to hold policy settings constant
across warmup and measurement, all **37 affected policy/validation tests** passed.
`git diff --check` also passed.

CPU tests cover all nine policies, deterministic seeds, fixed48 bootstrap,
runtime-vs-memory discrimination, checkpoint changes, causal history, train-only
calibration, and test-row rejection. A mock-CUDA end-to-end test generates all 27
policy/repetition artifacts for one analytic validation video, runs the real
scorer and raw auditor, and freezes a selection. Only CUDA/hardware and clean-Git
boundaries are mocked; these fixtures are not scientific measurements.

No real training, validation winner, test scoring or paid GPU run was performed
by this integration task. Collection may continue throughout.
