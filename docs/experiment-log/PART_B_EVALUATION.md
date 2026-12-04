# Part B: Data, evaluation, and scheduling decisions

## What this part builds

The measurement and decision system that establishes when longer chunks help and whether observable signals can allocate computation effectively. Part B owns data, scoring, features, and policies; [Part A](PART_A_EXECUTION.md) runs Point4D. Shared interfaces are in [RESEARCH_PLAN.md](RESEARCH_PLAN.md).

## Tasks in order

1. Inspect accessible annotated synthetic data. Define sequence/scene-family splits, input/query mappings, annotation validity, and coordinate conventions. Start with points on one moving object. Design occlusion duration/boundary-phase conditions; distinguish selecting existing examples from rendering controlled scenes with valid ground truth.
2. Build trajectory error, threshold accuracy/survival, and fixed-interval post-reappearance metrics. Check known trajectories, masks, and coordinate transforms, then score Part A's first real output.
3. Analyze fixed 48/64 by video, difficult points, occlusion duration/phase, and added visible evidence. Include harmful and negligible changes as well as successes.
4. Specify common scoring frames, points, masks, and endpoint before paired collection. Convert Part A's paired outputs into error_48, error_64, benefit, and separate cost/provenance records. Keep ground-truth diagnostics outside deployable features.
5. Implement confidence features first. Add motion, valid predicted visibility, aligned overlap disagreement beyond the initialization anchor, and alignment residuals only if exposed. Tag decision-time availability and missing signals. Never use the unrun 64 candidate or ground truth to select it.
6. Build fixed/random policies for both timings, previous-confidence direct selection, and standard-pass confidence extension. Tune thresholds and comparable-compute operating points on validation scenes. Add richer rules only when signals exist.
7. Train a small regressor/MLP only if paired outcomes show meaningful variation and features predict benefit. Keep direct and standard-pass feature sets separate. Fit preprocessing on training data, tune on validation, and assess state shift before requesting additional training rollouts.
8. Score full held-out policy rollouts. Produce accuracy/FLOP/runtime curves, feature ablations, video-level uncertainty where justified, failures, and later heterogeneous-occlusion tests.

## Proposed owned files

- `src/adaptive_point4d/data.py`, `metrics.py`, `features.py`, `policies.py`.
- `scripts/prepare_manifests.py`, `evaluate.py`, `build_labels.py`, `train_controller.py`, `plot_results.py`.
- Split/condition manifests, policy configs, evaluator checks, reviewed summaries and figures.

Keep related rendered variants in one split. Large data and generated videos stay out of Git.

## Parallel work and handoffs

Start immediately with data inspection, conditions, manifests, metric checks, plotting, and policy interfaces. Synthetic prediction fixtures validate calculations while Part A establishes GPU execution; replace them with one real-model integration fixture early. Training waits for paired data and the evidence gate.

Receive: trajectories, confidence and available optional signals; paired predictions and continuation provenance; actual schedules, complete cost ledgers, failures, and whole-video execution.

Deliver: manifests, explicit evaluation/scoring/endpoint protocol, feature extraction, callable policy implementations, frozen validation-selected configs, and held-out run specifications.

## Completion checks

Verify scene-family split isolation, annotation/query mappings, consistent coordinate/scale evaluation, reappearance events, identical branch scoring sets, no ground truth in deployment features, and correct failure denominators. Match actual total compute, not extension count. Charge discarded standard passes, report peak memory separately, and label hindsight selection as a local diagnostic.

First deliverable: an evaluator/manifest that scores Part A's baseline. First joint finding: extension opportunity and cost. Scheduler training follows only if that evidence supports it.
