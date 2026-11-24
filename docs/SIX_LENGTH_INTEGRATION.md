# CPU integration check — November 23, 2026

Branch: `integration/six-length-cpu`. This isolated worktree integrates collector
`d215cd77313140dfd9daab0675cd34f6bb1b45b6` with Vivian's scheduler
`2c3ddf96f5507927b637f3406992d511385fca2a`. Active collection may advance beyond
these revisions; this check does not modify its checkout or GPU jobs.

## Reproduce

```sh
python3 -m pytest -q tests/test_scheduler_integration.py
python3 -m pytest -q
```

Verified locally: **290 passed**, with three dependency deprecation warnings,
in 72.97 seconds. The new integration file alone passed both tests in 6.19
seconds. `git diff --check` passed.

The two new integration tests use temporary files and CPU-only synthetic tracks.
The first produces audited six-branch raw artifacts, constructs annotations with
different preferred lengths, invokes the real export CLI, retains only
`previous_accepted` rows, and invokes the training CLI with explicit lambda zero.
It checks all four saved models have six finite outputs, then loads each through
`learned_direct` and runs the actual tracker session with a synthetic backend to
the end of the clip. The first action is 48; subsequent actions stay in the
six-length menu. Reading labels or annotation files during inference is blocked.
The evidence gate is not bypassed and every artifact remains measured=false.
The second test verifies the training CLI refuses test rows without writing a
checkpoint. Existing tests also check that each of the six lengths can be chosen.

## Integration changes

Resolved overlapping contract definitions so version 0.3 supports six-length
policy decisions while old manifest and policy versions retain their menus.
Resolved scheduler constants while retaining explicitly declared legacy
three-length collector rows and dynamically sized model outputs.

## Remaining blockers before final GPU comparisons

**Update:** the implementation gaps below were subsequently addressed on this
integration branch. See [SIX_LENGTH_VALIDATION.md](SIX_LENGTH_VALIDATION.md) for
the replacement workflow and its remaining real-data/GPU verification steps.
The list below records findings from the initial integration check.

1. **Runtime objective:** `scheduler.py` and the training CLI still expose
   `lambda_m_per_gib`; `choose_length` penalizes memory rather than measured
   runtime. The smoke test intentionally uses zero penalty. Do not interpret it
   as verification of the declared runtime-constrained selection protocol.
   Runtime exists in exported pass ledgers/branch costs; its inference lookup and
   units need an agreed implementation. Memory stays a reported metric.
2. **Shared baseline runner:** `run_policy.py` uses `EXECUTION_POLICY_NAMES`,
   which has no fixed_80/fixed_96/fixed_128 or six-way random/confidence policy.
   The existing three-way fixed_32 path requires a 0.2 manifest. Extend these
   policies for explicit 0.3 runs before claiming a matched nine-policy test.
3. **Deployment selection:** the trainer currently sets `selected_model` by
   label validation MSE. This is diagnostic, not the required full-rollout
   runtime-budget selection. Explicitly enumerate candidate models, run
   validation, and freeze the deployment model/lambda with the selection receipt.
4. **Row availability:** export includes both `previous_accepted` and
   `standard_pass`. The deployment training handoff must explicitly select only
   `previous_accepted`, as this integration test does.

No real label files, GPU measurements, held-out evaluation, validation winner,
or trained research model were produced by this check. Synthetic success proves
software compatibility only; it does not establish tracking quality or speed.
