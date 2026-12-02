# Research and implementation plan

## Question, scope, and status

Can changing temporal context at successive chunk boundaries improve long-range 3D point tracking at comparable total computation?

Keep Point4D frozen. Initially compare 48 and 64 frames with an eight-frame overlap, subject to actual model and GPU feasibility. A shared length can change at every boundary. It is neither one length for an entire video nor a separate schedule for every point.

Status: a Part A fixed-baseline runner and local input/CLI checks are implemented. One fixed-48 GPU smoke test completed and passed output-structure/finite-value checks; see [THUNDER_BASELINE.md](experiment-log/THUNDER_BASELINE.md). No accuracy benchmark, fixed-64 comparison, or adaptive-policy benefit is established. See [PART_A_START.md](experiment-log/PART_A_START.md) for current commands and limitations. These are engineering notes, not graded submission prose. See [AI_USAGE.md](AI_USAGE.md) for assistance history.

Start with sparse points on one moving object in annotated synthetic video, then test heterogeneous occlusions. Even points on one object can have different visibility; measure difficult-point behavior as well as averages. Longer context may include a reappearance, but cannot guarantee recovery of a wrong incoming query or an occlusion beyond its reach. Whether longer windows hurt accuracy is an experimental question. If they consistently help, scheduling becomes allocation of computation.

Compare two decision timings after the initial diagnostics:

- **Direct selection:** choose the next length from previous accepted outputs and run one candidate.
- **Inspect and extend:** run the standard 48-frame candidate, then accept it or rerun 64 from the same saved incoming state. Count both passes when extending.

Neither timing is assumed superior. Processing is offline or buffered. Ground truth is for training labels and evaluation, never deployment decisions. Adaptive overlap, per-point schedules, backward recovery, backbone finetuning, and reinforcement learning are deferred. A 32-frame fixed baseline is optional after 48/64 feasibility is established.

## Two parallel parts

| Part | Responsibility | Output |
| --- | --- | --- |
| [A: Tracking execution](PART_A_EXECUTION.md) | GPU setup, Point4D integration, chunks and state, fixed/paired runs, policy execution, profiling | Predictions, reproducible run manifests, and measured costs |
| [B: Evaluation and scheduling](PART_B_EVALUATION.md) | Data and splits, controlled conditions, metrics, features, rules, conditional learning, analysis | Scores, extension labels, policies, and figures |

Part A owns how a chosen action runs. Part B owns how actions are selected and results are scored. Both review interfaces, alignment, failures, and cost accounting. Responsibilities are assigned by part, without names.

## First experiments, in order

### 0. One complete real baseline

A verifies upstream dependencies/checkpoints and actual GPU execution. B establishes annotation/query mappings and an evaluator. Pass one real prediction fixture through both systems before scaling. Synthetic prediction fixtures can validate metric calculations but do not establish that Point4D ran.

### 1. Fixed 48 versus fixed 64

Use identical videos, query IDs, resolution, and frame sampling. Include no occlusion, short occlusion with useful evidence in both windows, reappearance available only in the longer extension, and occlusion beyond both windows. Vary boundary phase as well as duration and include multiple motion/scene configurations.

Begin with an affordable annotated synthetic subset. Selecting examples offers less control than rendering a simple textured object and occluder with valid 3D trajectories, cameras, and visibility. Label selected versus explicitly controlled conditions accurately. Demonstrations without suitable reference annotations are qualitative only.

Measure whole-video tracking and post-reappearance error, survival, runtime, FLOPs where measurable, and peak memory. Report whether longer windows help, hurt, or have little effect. Fixed comparisons do not isolate local decisions because the policies accumulate different states.

### 2. Paired choices from the same predicted state

At prespecified development boundaries, save the incoming predicted state and independently run 48 and 64. Sample easy and difficult intervals, not only known failures. Continue each branch with the same fixed policy to a common global endpoint. Score identical future frames, points, and annotation masks with consistent terminal handling.

Example with inclusive frame indices: after a common 0–47 prefix, candidates cover 40–87 and 40–103. Reappearance at 91 is initially visible only to the longer candidate; the short branch may see it in its next chunk. Score a common subsequent interval rather than each candidate's own length to measure downstream benefit.

A exports both predictions and costs; B calculates error_48, error_64, and benefit = error_48 - error_64. Keep cost separate from error so penalties can be retuned without rerunning the tracker. A ground-truth local best choice is a hindsight diagnostic, not a globally optimal schedule or deployable policy. Ground-truth visibility can explain gains in analysis, not enter deployment features.

Proceed to learning only if extension benefits vary meaningfully and observable features show predictive value. Otherwise investigate the failure mechanism or report limited opportunity.

### 3. Rules and conditional learning

Compare fixed 48/64, random choices, previous-confidence direct selection, and standard-pass confidence extensions. Include a random comparator for each decision timing to match monitoring overhead. Add predicted visibility or aligned-disagreement rules only when valid signals exist.

Tune thresholds and compute operating points on validation scenes. Evaluate full held-out videos with decisions affecting subsequent states. Compare at comparable total compute, not merely equal extension frequency. If justified, train a small benefit regressor/MLP and compare confidence-only with richer features. Separate the features available to the two decision timings. Collect another training round on policy-generated training states only if material state shift warrants it.

## Shared interface to agree before parallel implementation

These are proposed contracts, not implemented APIs. Version them together.

| Object | Required information | Producer / consumer |
| --- | --- | --- |
| Sequence manifest | Sequence/scene-family ID, split, frame IDs, sampling, input size, query IDs and pixel mapping, annotation paths and coordinate conventions | B to A and evaluator |
| Incoming state | Immutable state ID, handoff frame, same-time predicted coordinates, original appearance descriptors, prior geometry/transforms needed to continue, committed-prefix boundary | A to runner |
| Chunk result | Global frame/query IDs, raw local and aligned global trajectories, confidence, explicitly available optional signals, costs, input-state/config IDs | A to B |
| Feature record | Values, missingness, version, availability stage (previous accepted outputs or standard pass), matching IDs; no ground truth | B to policy |
| Paired record | Both branch references, common scoring frames/points/masks, continuation config, per-branch costs | A to B |
| Label record | error_48, error_64, benefit, costs, split and provenance; separate from deployable features | B to trainer |
| Policy decision | Direct mode: 48 or 64 before inference; extension mode: accept or extend after standard-pass features | B to A |
| Run manifest | Upstream commit/checkpoint, hardware/environment, seed, data/config/feature versions, actual windows, complete cost ledger, output references | A with B metadata to analysis |

Ground-truth arrays stay in the evaluation/label path. Benchmark query initialization must follow a documented protocol; never reset to ground truth at branch boundaries. Mock records unblock early work, then one actual baseline fixture verifies integration.

## State and scheduling correctness

For accepted inclusive window [s,e], next start h = e - 8 + 1. Candidate endpoints are h+47 and h+63. Enforce coverage and positive forward progress. Agree on final-window handling; if a truncated length is unsupported, resolve it explicitly rather than silently changing sampling or padding.

Transfer the prediction at global h into each candidate's coordinates and use its corresponding local source time. Preserve original appearance descriptors. Each candidate infers its own geometry and alignment from the same incoming information; do not reuse a transform from the rejected alternative.

Separate inference from commitment. A rejected pass must not modify accepted coordinates, transforms, descriptors, or output arrays. Define a committed prefix that retries cannot revise and a provisional overlap with one documented stitching convention. Reproduce upstream fixed scheduling first, then use consistent conventions for comparable experimental policies and report departures from upstream.

Checks cover local/global timestamps, known similarity transforms, branch isolation and restoration without aliasing, forward progress, terminal windows, fixed-policy reproduction, and equal-horizon scoring. Follow these with a small real-model integration run.

## Evaluation and computation

- Use one documented benchmark coordinate/scale alignment protocol. Do not fit each window independently to ground truth and hide accumulated drift.
- Predefine 3D error, threshold accuracy, survival/failure criterion, post-reappearance interval, annotation validity, and failed prediction handling.
- Report sequence averages, difficult-point statistics, occlusion-duration and boundary-phase bins, and whether the extension adds visible evidence. Include video-level uncertainty where sample size supports it; points are not independent videos.
- Profile actual calls at the tested lengths, resolution, query counts, and precision. Record FLOP estimates with unsupported operations and limitations. Frame counts alone are not a FLOP measure.
- Measure runtime on the same hardware with documented warmup and GPU synchronization. Charge alignment, feature computation, monitoring, discarded standard passes, longer retries, and continuation. Separate one-time loading and offline training/label collection from deployment costs.
- Plot accuracy against total FLOPs and runtime for equal-length complete videos. Select budget operating points on validation data and disclose residual mismatches. If FLOPs cannot be measured reliably, describe the evidence as runtime-matched, not FLOP-normalized.
- Peak memory is a separate feasibility measure. Record OOMs and failures rather than dropping them from comparisons.

Split by sequence/scene family before generating examples; keep related rendered variants in one split. Freeze test data and operating points before final evaluation.

## Joint checkpoints

1. Agree on manifest, output, policy, scoring, and endpoint contracts.
2. One real baseline passes through the evaluator.
3. Fixed 48/64 results and a jointly inspected failure.
4. Small paired-choice dataset with audited state restoration and costs.
5. Evidence-based decision about rules and learning.
6. Held-out whole-video comparisons, figures, and limitations.

The original brief records a December 2 presentation and December 4 report deadline. No milestone is marked complete without evidence. Preserve raw results/configs and pin upstream dependencies; keep external source, large data, weights, and media out of Git.

## References and attribution

- [Point4D paper](https://arxiv.org/abs/2609.09145) and [upstream code](https://github.com/point-4d/Point4D): verify and pin before execution.
- [PointOdyssey](https://arxiv.org/abs/2307.15055): candidate annotated synthetic dataset; verify access and annotation/evaluation conventions.

Adaptive tracking resources and windows have prior work. Neither an MLP nor a new backbone application establishes novelty. Further literature verification is required before a method claim. Record actual assistance; course submission drafts remain student-authored under the project instructions.
