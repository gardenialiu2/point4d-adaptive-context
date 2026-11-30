# Executable cost protocol

> Current redesign override: Gardenia has removed automatic runtime-budget selection and deferred mixed-history collection. Numeric runtime eligibility rules below are historical. See [the active redesign plan](SCHEDULER_REDESIGN_PLAN.md). Keep measurement/provenance checks; Gardenia/Vivian own validation tradeoff and lambda decisions.

Declared November 21, 2026, before any new validation or test run. This engineering decision supersedes the additive peak-memory proposal in Vivian's preserved commit `86e989b`. It does not change saved scores or fit a penalty to the two development clips. Point4D stays frozen; lengths are 32/48/64 and overlap is eight.

## Primary comparison

Choose the complete policy configuration with the lowest validation mean 3D EPE subject to a measured runtime budget. The primary budget is **1.0 times fixed-48** on the identical video/query cohort through the same policy runner. Declare **1.25 and 1.5 times** as secondary operating points now, rather than choosing a favorable budget after seeing held-out results.

For each configuration and video, collect three measured repetitions after the same declared warmup procedure. Take median policy-execution seconds across repetitions. Sum the per-video medians and divide by the corresponding sum for fixed-48. A configuration qualifies at budget B only if that ratio is at most B. Average EPE within each video using the declared scorer; average across repetitions, then average videos with equal weight. Select lowest mean EPE; break exact quality ties by lower runtime, then stable configuration ID. Fixed-48 is the valid fallback at every declared budget. Do not substitute a failed reference or silently remove a hard video.

Report allocated and reserved CUDA peak bytes for every repetition and whole-video rollout, plus OOMs/failures. Memory is a feasibility constraint and reported outcome, not an additive per-boundary reward. Peak memory across a rollout is a maximum: a single 64-frame pass can set the whole video's capacity requirement. Adding or averaging local peaks cannot demonstrate a reduction in that maximum. A 32-frame candidate followed by fixed-48 continuation can have the same branch peak as 48. Existing saved ledgers exhibit this behavior.

This supports a limited claim about quality at declared measured runtime budgets on the chosen hardware. It does not establish FLOP equivalence, universal speedup or adaptive peak-memory savings. FLOPs remain unmeasured. Existing single-repeat upstream-only baseline timings are development evidence, not the denominator for this comparison.

## Measurement scope and provenance

Every fixed, random, confidence or learned comparator must use `scripts/run_policy.py`, the same raw-pass/event callbacks, scoring settings, frozen inputs and hardware/software environment. The runtime scope is `full_policy_execution_wall`: the execution loop includes all attempted/rejected passes, immutable-state handling, features, decisions and pass/event journaling. Input decoding/preparation, model loading, warmup and final contract validation/export serialization are outside this scope and must be reported separately. This is not full-command elapsed time.

Record source/checkpoint/configuration hashes, GPU/software identity, frame/query/ground-truth identities, resolution, scoring protocol, seed, decision timing, callback settings, repetition IDs, measured status and raw run/score hashes. An immutable configuration includes policy settings and stochastic seeds. Keep seeds matched across comparators. Warmups cannot become measured repetitions. Failed/OOM candidates are infeasible; incomplete repetition grids, mixed scopes or mismatched cohorts invalidate selection input. Invalid fixed-48 reference data is fatal.

Use [the locked declaration](../configs/cost_objective.json) and the CPU-only selector:

```sh
python3 scripts/select_validation_policy.py --help
```

The selector consumes canonical validation records and produces a receipt with the chosen configuration/hash for each budget. Synthetic tests establish budget logic and input rejection. It does **not** itself ingest raw tracker artifacts, supply a policy or create scene splits. The implemented `scripts/audit_validation_records.py` adapter now derives these records from actual run/result/track/pass/score files, revalidates frozen RGB/query/annotation identities and split isolation, recomputes the existing scorer and retains artifact hashes. Run the adapter before selection and keep its audit receipt; hand-written canonical rows alone are not audited measurements. Never manually relabel pilot results as validation records. See the [canonical input contract](../src/adaptive_point4d/cost_objective.py) and the explicitly synthetic example builder in [its tests](../tests/test_cost_objective.py). Completed records must also attest full valid-observation coverage, with no missing/nonfinite scored predictions; finite EPE alone is insufficient.

## Data and policy freeze

Keep `pointodyssey-r4_new_f` and `pointodyssey-scene_d78_0318_3rd` in development only; exclude these families from new fitting, validation and held-out testing. Freeze scene-family-disjoint train/validation/test declarations, frame/query selection, motion/occlusion conditions, scorer and candidate configurations before GPU collection. Declared initial eligibility and motion grouping can guide data preparation; future annotations cannot become policy features. A duration bin alone does not establish reappearance only in one candidate window.

Train any optional predictor/preprocessing only on training families. Select thresholds/configurations on validation families, save the receipt and freeze policies before opening test scores. Ground truth is for offline preparation/scoring and never policy inference. On test, evaluate every frozen comparator on the same full videos; report actual test runtime ratios even when they exceed validation budgets. Do not retune using test outcomes.

The current six correlated development triples all prefer 64 under pure EPE and do not support a useful accuracy-label classifier. Same-state candidate-plus-fixed-48-continuation measurements are offline one-step diagnostics/surrogates, not complete adaptive-rollout costs or globally optimal schedule labels. Any future surrogate-training target must state its continuation and cost scope. Full-policy validation decides which complete configuration qualifies for a budget. Fixed/random/confidence comparison can proceed without a learned model once frozen selectors and execution checks exist.

## Remaining execution gates

No new GPU session is authorized by this document. Before requesting one: validate independent manifests and the importer on representative remote data; supply runnable candidates (three-way confidence/learned implementations are still absent); extend/pass the real-GPU three-way policy-rollout gate; pass the artifact auditor on the actual collected records; and predeclare collection budget/failure accounting. The existing tracker/branch gate passed 32/48/64, but the older policy gate covered only fixed-48/fixed-64 and scripted accept/extend. These are distinct checks.
