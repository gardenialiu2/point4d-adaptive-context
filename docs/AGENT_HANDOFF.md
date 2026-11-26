# Implementation starting points

**Current scheduler status:** read [Point4D scheduler experiment handoff](SCHEDULER_CURRENT_HANDOFF.md) first. The November 25 full-video validation found no primary-budget winner. The November 26 update identifies separate six-feature models, reported test-prefix and occlusion results, and a new short-menu option. Reconcile those experiments before scheduling more runs. Older execution plans below describe earlier stages.

The current plan has two unnamed parallel parts:

- [Part A: Tracking execution and experiment runner](PART_A_EXECUTION.md).
- [Part B: Data, evaluation, and scheduling decisions](PART_B_EVALUATION.md).

Read [RESEARCH_PLAN.md](RESEARCH_PLAN.md) for shared interfaces, experiments, evidence gates, and compute accounting. It supersedes the earlier joint length/overlap and backward-recovery implementation scope. A fixed-baseline runner and local checks are implemented. The first fixed-48 GPU smoke test completed and its arrays/manifest were inspected; see [THUNDER_BASELINE.md](THUNDER_BASELINE.md). Accuracy and adaptive-policy comparisons remain unverified. Current setup commands are in [PART_A_START.md](PART_A_START.md).

Agree on a small manifest and output format. Part A verifies real-model execution while Part B prepares data/evaluation. Integrate one real baseline before scaling paired experiments. Train a scheduler only if the diagnostics support it. Compare direct length selection with standard-pass extension rather than assuming one is superior.

Preserve provenance, keep large dependencies/data/weights out of Git, and record actual assistance in [AI_USAGE.md](AI_USAGE.md). The proposal/report first drafts remain student-authored under the project instructions. Do not assume the current environment has research GPU access. Repository work does not authorize messaging collaborators or publishing changes without the user's instruction.

Latest execution status: [Part A → Viv: results and review handoff](VIV_HANDOFF.md) covers the completed two-sequence 32/48/64 batch, six scored same-state triples, saved features/figures and verified GPU shutdown. 64 has lowest EPE in every current case; the action-variation gate does not pass. Final policy evaluation still needs the agreed objective, independent splits and Part B's validation-frozen settings/loader if justified.
