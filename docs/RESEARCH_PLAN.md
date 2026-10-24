# Research and implementation plan

## Purpose and ownership

Build and evaluate an occlusion-aware scheduling layer around frozen Point4D. The core predicts tracking risk and selects temporal context; the extension uses later observations to investigate recovery from drift. This is a working engineering plan for a two-person CS2883 project with access to a research GPU, not the students' written course submission.

The student-originated direction is to predict chunk duration or overlap so that points are less likely to be lost. The specific controllers, experiments, and recovery procedure below are AI-assisted brainstorming, subject to student revision and empirical validation. No experiments have been run.

## Problem and grounding

Point4D chains trajectories between overlapping video chunks using 3D queries. Its stated limitations include absence of retained scene-feature memory, unreliable inference when a point remains invisible throughout a chunk, and accumulated depth/alignment errors. Its main long-video evaluation uses length 48 and overlap 8; the repository examples/defaults also include length 64 and overlap 16. Pin and inspect the actual upstream version before reproducing either configuration. [1, 2]

The proposed question is whether tracking-risk signals can select better temporal context at a comparable computational budget. A longer window may contain useful observations across an occlusion. Greater overlap may preserve earlier observations and improve transfer, but also increases repeated work and reduces forward progress. Neither is assumed to improve all sequences.

Define "lost" operationally as sustained trajectory error above a chosen threshold, not merely invisibility. Report both accuracy during an annotated occlusion, where ground truth is valid, and accuracy after reappearance. A point can remain tracked while invisible, or be visible but tracked incorrectly.

## Contributions to investigate

### Core

1. Characterize the sensitivity of point survival to chunk length, overlap, and occlusion duration.
2. Predict near-future tracking risk from available outputs of a frozen backbone.
3. Select chunk length and overlap to reduce tracking error or computation relative to strong fixed policies.

A compelling result is improved accuracy at matched cost, or comparable accuracy at lower cost. A carefully analyzed negative finding is also useful; do not portray parameter adaptation as an improvement without evidence.

### Extension

After obtaining a trustworthy observation following an occlusion, attempt backward tracking toward the last reliable pre-occlusion observation. Compare forward and backward estimates to identify and potentially repair an uncertain interval. Identity verification, reinitialization, backward-query behavior, and correction are research problems rather than available guarantees.

### Novelty boundary

The intended distinction is point-risk-conditioned temporal scheduling for dynamic 3D trajectories, not the general invention of adaptive windows. AIM-SLAM already adapts selected geometric context; LASER discusses adaptive window/overlap settings as a future direction. Audit Point4D follow-ups and tracking literature before making novelty claims. [3, 4]

## Scope

- Offline video processing; the scheduling policy initially uses only already-processed context. Any future-frame scan, lookahead, or retry is an explicitly separate variant with its cost recorded.
- Start with sparse points on one target object. A shared schedule may not suit every independently moving point; report difficult-point behavior instead of averaging it away.
- Keep Point4D weights frozen. Train only a small risk predictor or action scorer after establishing useful signals.
- Begin within supported/trained frame counts. Larger chunks are exploratory and may introduce memory problems or distribution shift.
- Start with one accessible annotated dataset and held-out sequences. Expand to a second dataset only after the baseline works.

## Scheduling and transfer specification

Use inclusive global frame indices. The current encoded window is [s,e], with L=e-s+1. Select action a=(L_next,O), where O is overlap length. Then:

    h = e - O + 1
    next window = [h, h + L_next - 1]
    forward progress = L_next - O

Require 0 < O <= L, L_next > O, and a strictly increasing window endpoint. Clip the final window consistently and log its actual length. Do not silently change frame sampling, image resolution, or point count across policies.

Initially transfer at h, the first shared frame. Use the established upstream chunk-alignment routine and the old prediction at global time h, transformed into the next chunk's coordinate frame. Set the new query's source-time index to the index corresponding to h. Retain the original appearance descriptor. Never assign a position from one timestamp to another timestamp.

Use upstream trajectory stitching for baseline reproduction. If variable windows require a custom stitching rule, specify it precisely and apply it to all comparable policies. Keep raw per-chunk predictions for debugging. Do not independently align each point/window to ground truth, which would hide accumulated errors.

Changing the handoff frame inside the overlap is an optional later ablation, not part of the first controller. If attempted, both source time and camera-coordinate conversion must be correct.

## Core method

### 1. Baseline and instrumented scan

Inspect code/checkpoint availability, license terms, decoder query semantics, confidence outputs, visibility access, alignment, and evaluator definitions. Verify the public repository and checkpoints can actually run on the available GPU.

From each processed chunk, calculate candidate features:

- Confidence median, lower quantile, recent slope, and low-confidence fraction.
- Scale-normalized displacement and acceleration, with camera-motion confounds documented.
- Fraction of points close to the image boundary using estimated cameras.
- Visibility history only if a valid predicted signal is accessible; never substitute test ground-truth visibility.
- Overlap disagreement after coordinate alignment, only when both relevant windows have already been computed. This is unavailable for a not-yet-run candidate unless its extra inference is counted.

Aggregate over the target group while preserving a statistic for its difficult points. Check missing-feature cases and verify calibration rather than treating confidence as a probability.

### 2. Fixed-setting sweep and selection headroom

First vary length with overlap fixed, then vary overlap with length fixed. Proposed initial values are lengths {32,48,64} and overlaps {8,16,32}, excluding invalid combinations and respecting measured memory limits. Reproduce the paper setting and repository setting separately.

Measure outcomes by occlusion duration and distance to a handoff. Test whether errors arise from temporal evidence, geometry alignment, or both. Where valid, a diagnostic using reference cameras/alignment can isolate geometry effects, but it must be labelled as an oracle and not included as a deployable method.

For development sequences, branch from the same predicted state and try candidate actions. Continue every branch to the same future horizon with a common fixed continuation policy. The ground-truth-selected best branch is a hindsight diagnostic, not an achievable accuracy bound for every learned policy.

Proceed to learning when schedules offer meaningful differences across intervals and observable features show predictive value. If they do not, investigate the failure mechanism rather than manufacturing a positive claim.

### 3. Lightweight policy

Start with a simple threshold heuristic as a baseline. Then use a small MLP or another lightweight supervised scorer, taking state features plus a candidate action. Predict future tracking loss and optionally failure probability. Choose the action minimizing:

    predicted tracking loss + lambda * predicted computational cost

All outcome labels must use the same future horizon and point set. Record measured runtime, including continuation steps, rather than equating frame count with cost. Choose lambda on development data and report an accuracy/runtime tradeoff, not one conveniently selected operating point.

Use predicted tracking states, not ground-truth resets, when collecting examples. Split by video/scene before creating overlapping windows. After initial training, collect additional examples along the policy's own trajectories if state-distribution shift is material. Do not introduce reinforcement learning unless supervised action scoring demonstrably cannot support the task.

At inference the controller chooses one action. Branching over alternatives belongs to label collection or to a separately costed search baseline.

## Recovery extension

1. Mark intervals with suspected drift and save the last reliable pre-occlusion state.
2. Obtain a candidate post-occlusion observation using the predicted track and appearance evidence. Define acceptance checks and compare to a no-recovery fallback. Visibility alone does not establish identity.
3. Verify on a short known trajectory that backward queries or explicitly reversed-video inference work and that coordinate/time transformations are consistent. API flexibility is not proof of backward-tracking accuracy.
4. Run backward from an accepted candidate toward the earlier anchor.
5. Compare forward/backward estimates in a common coordinate system and evaluate a gated trajectory selection or constrained refinement. Begin with selecting the more supported trajectory; do not default to arithmetic blending, which can create an incorrect path between two errors.
6. If agreement is inadequate, abstain from correction and retain the baseline output with an uncertainty flag. Report failed recovery attempts and false corrections.

Use oracle post-occlusion anchors only to diagnose whether recovery has potential. The main result must use estimated anchors and include the cost of their acquisition. Inconsistent but plausible trajectories and shared forward/backward mistakes are explicit failure cases.

## Evaluation and acceptance criteria

Use PointOdyssey or Dynamic Replica held-out sequences as initial candidates because they appear in Point4D's evaluation; confirm actual access, annotation validity, licensing, and download size first. Use real videos for demonstrations only unless they have suitable reference annotations. Do not present a development subset as a full benchmark reproduction.

Compare:

- Original fixed policy, with exact code/config recorded.
- Best fixed policy selected on development data.
- Always-large-overlap and always-long-window settings.
- Heuristic adaptive policy.
- Learned overlap-only, length-only, and joint policies.
- Core plus recovery, only after the core evaluation works.
- Hindsight/oracle selection separately labelled as diagnostic.

Metrics:

- Upstream 3D endpoint error and threshold accuracy, with identical scale alignment.
- Upstream survival definition where available; additionally predefine a sustained-failure measure if needed and distinguish it by name.
- Error and recovery rate after reappearance; hidden-interval error only where reference trajectories are valid.
- Per-sequence runtime, peak GPU memory, number of encoded frames, handoff count, retries, and recovery cost.
- Risk-prediction precision/recall and calibration where appropriate, including a simple confidence-only comparator.

Average across sequences as well as points. Report scene-level uncertainty intervals when sample size permits. Separate dynamic points, occlusion-duration bins, and failure cases. Use a single documented benchmark alignment protocol across methods. Do not count abstained points as successful or remove hard points from the denominator.

The evidence gate for the core is held-out improvement over the best fixed baseline at comparable measured cost, or comparable accuracy for less cost. No numeric improvement target is promised. The extension must improve a predefined recovery metric without unacceptable false corrections; otherwise report it as an exploratory result.

## Implementation organization

Suggested future modules, to create only when their responsibilities are validated:

    src/adaptive_point4d/backbone.py       # adapter to pinned upstream
    src/adaptive_point4d/scheduling.py     # valid windows and policy interface
    src/adaptive_point4d/features.py       # decision-time observable features
    src/adaptive_point4d/handoff.py        # time/frame transforms and stitching
    src/adaptive_point4d/recovery.py       # optional backward consistency
    scripts/run_baseline.py
    scripts/sweep_schedules.py
    scripts/collect_action_labels.py
    scripts/train_controller.py
    scripts/evaluate.py
    configs/
    tests/
    results/                             # small reviewed summaries only

Do not vendor large upstream source, weights, or datasets. Record the upstream commit, checkpoint identifier, environment, random seeds, split manifests, resolution, frame sampling, point selection, actual schedules, and hardware in every run manifest.

Meaningful tests should cover forward progress, overlap endpoints, final-window truncation, same-time query transfer, identity/known similarity transforms, consistent global coordinates, and equal-horizon scoring. Then perform a small real-model smoke test. Do not create an extensive scaffold before validating the dependency.

## Milestones and proposed division

- October 24–27: verify upstream and hardware; reproduce a small baseline; inspect failure cases and closest prior work.
- October 28–30: initial fixed-setting sweep and plots; students finalize their own research framing, contribution split, and proposal. Proposal due October 30 at 11:59 p.m. America/New_York.
- October 31–November 8: robust evaluation harness, risk features, and heuristic scheduling.
- November 9–18: branch labels, learned scorer, held-out core experiments and ablations.
- November 19–25: recovery extension if the core is stable; otherwise improve core analysis and failure attribution.
- November 26–December 1: freeze principal experiments, prepare demo and figures, and write student-authored presentation/report material.
- December 2: in-class presentation.
- December 3–4: final verification and report completion; report due December 4 at 11:59 p.m. America/New_York.

Proposed responsibility split, subject to the students' choice: one person owns backbone integration, scheduling, and data collection; the other owns risk modelling, evaluation, and recovery. Both inspect failures, review comparisons, and write their own portions of the report.

## Demo and report evidence

Target a side-by-side video with baseline and proposed tracks, a timeline showing actual window choices, risk signals, and an explicitly marked recovery event. Use representative failures as well as successes. Show measured results only; distinguish hypothesized illustrations from data. The course report is four pages excluding references, so prioritize one core method diagram, one failure-setting figure, quantitative comparison, and essential ablations.

## References

1. [Point4D paper](https://arxiv.org/html/2609.09145): method, limitations, and evaluation protocol.
2. [Point4D repository](https://github.com/point-4d/Point4D): inspect and pin before implementation.
3. [AIM-SLAM](https://arxiv.org/abs/2603.05097): related adaptive geometric context selection.
4. [LASER](https://merl.com/publications/docs/TR2026-055.pdf): related streaming reconstruction and discussion of adaptive settings.

These references motivate the plan; they do not establish the proposed method's novelty or efficacy.
