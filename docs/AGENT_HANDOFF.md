# Implementation starting points

The current plan has two unnamed parallel parts:

- [Part A: Tracking execution and experiment runner](PART_A_EXECUTION.md).
- [Part B: Data, evaluation, and scheduling decisions](PART_B_EVALUATION.md).

Read [RESEARCH_PLAN.md](RESEARCH_PLAN.md) for shared interfaces, experiments, evidence gates, and compute accounting. It supersedes the earlier joint length/overlap and backward-recovery implementation scope. A fixed-baseline runner and local checks are implemented; no GPU experiments are verified. Current setup commands are in [PART_A_START.md](PART_A_START.md).

Agree on a small manifest and output format. Part A verifies real-model execution while Part B prepares data/evaluation. Integrate one real baseline before scaling paired experiments. Train a scheduler only if the diagnostics support it. Compare direct length selection with standard-pass extension rather than assuming one is superior.

Preserve provenance, keep large dependencies/data/weights out of Git, and record actual assistance in [AI_USAGE.md](AI_USAGE.md). The proposal/report first drafts remain student-authored under the project instructions. Do not assume the current environment has research GPU access. Repository work does not authorize messaging collaborators or publishing changes without the user's instruction.
