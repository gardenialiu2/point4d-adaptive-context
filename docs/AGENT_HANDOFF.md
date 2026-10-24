# Implementation agent handoff

## Task

Implement and evaluate the core of this research project: risk-guided temporal context scheduling around a frozen Point4D backbone. Read README.md, docs/RESEARCH_PLAN.md, and docs/AI_USAGE.md first. The recovery extension is secondary and should not delay a valid core experiment.

The user has selected this direction for a two-person CS2883 final project with a research GPU. Do not replace it with a generic reconstruction-confidence project. Do not assume the current machine has that GPU or that checkpoints are already present. This repository currently contains planning documentation only.

## First work session

1. Inspect the repository and available execution environment. Determine the GPU/VRAM, Python/runtime options, storage, and whether a remote research machine is needed. Inspect without exposing credentials. Ask only for access details that cannot be inferred.
2. Inspect https://github.com/point-4d/Point4D and its license, dependencies, checkpoint access, and current inference code. Pin an upstream revision in a reproducible dependency/setup record. Keep external source under ignored third_party/ or a separately managed checkout; do not push upstream weights/data.
3. Check exact chunk length/overlap defaults, source-time and camera indexing, alignment and stitching, confidence access, and whether visibility predictions are exported. Document what exists instead of inventing APIs. Investigate backward-query feasibility only enough to identify extension risks.
4. Run a tiny baseline on an upstream example or permitted local clip. Record hardware, duration, peak memory, frame count, point count, and output locations. If GPU access is missing, complete CPU-side scheduler and evaluator work and state exactly what remains unverified. Do not claim model execution succeeded without running it.
5. Reproduce fixed scheduling in an adapter before modifying the policy. Ensure identical windows reproduce baseline behavior within documented numerical tolerance.
6. Add a minimal configuration-driven fixed-setting sweep and result manifest. Begin with an affordable subset and estimate costs before downloading full datasets or launching long jobs.
7. Produce the first useful artifact: a measured comparison of fixed schedules, with one inspected tracking failure and a recommendation about which risk signal/action to test next.

## Core implementation contract

- Frozen Point4D; lightweight heuristic then supervised controller.
- Action selects next length and overlap. For current inclusive window [s,e], next start h=e-O+1 and next end h+L_next-1. Require positive forward progress and valid shared frames.
- Transfer the old trajectory position at h into the new chunk's coordinates and use the correct local source time. Preserve the original descriptor initially.
- All actions are compared over a common future horizon, with predicted initial states and a fixed continuation policy during label collection.
- Split by sequence/scene before generating training examples. Never use ground-truth visibility, positions, future error, or hindsight best actions as test-time controller inputs.
- Candidate runs for training labels are offline costs. Any candidate search, retry, or lookahead at inference is included in measured runtime.
- Evaluate learned overlap-only and length-only policies before claiming a benefit from joint adaptation.
- Start sparse on one object. Avoid an unvalidated per-point scheduling system with prohibitively many encoder calls.
- Preserve raw results and configs; do not fabricate benchmark scores, novelty claims, or visually plausible but unmeasured improvements.

## Decision gates

Baseline reproduction precedes controller training. Fixed sweeps and a hindsight diagnostic should show schedule-dependent outcomes. A confidence-only heuristic is a required comparator. Recovery starts only after baseline, alignment, and core evaluation are reliable.

Use the first scientific findings to adjust candidate actions. Do not add complexity merely to match the initial plan. If all settings perform similarly, report that result and investigate causes with the students.

## Deliverables

Provide tested source, reproducible commands/configs, a pinned dependency record, split/run manifests, concise measured results, known limitations, and the next experiment. Keep datasets, credentials, generated media, and weights out of Git. Add an entry to docs/AI_USAGE.md describing your actual assistance.

Do not write the students' first draft of the graded proposal or report. Engineering notes, implementation, analysis, and feedback on their own writing are permitted by the supplied course policy. This handoff authorizes work in this repository; do not message collaborators or create other chats unless the user separately asks.

## Copyable starter request

Read docs/AGENT_HANDOFF.md and docs/RESEARCH_PLAN.md in this repository. Begin the first work session: verify Point4D code/checkpoints and available hardware, reproduce a small fixed-schedule baseline, then implement an instrumented fixed-setting sweep. Keep the backbone frozen, preserve the benchmark protocol, and report actual measurements and blockers. Build toward risk-guided chunk-length/overlap scheduling; reserve backward recovery for the extension. Keep course submission prose student-authored.
