# Adaptive temporal context for Point4D

CS2883 final project studying when changing chunk length improves long-range 3D point tracking at comparable computation.

**Status:** The current Part A development batch is complete: six fixed 32/48/64 baselines and six same-state triples across two clips are scored. 64 has the lowest mean 3D error in every comparison, so the current action-variation training gate does not pass. Outputs and source are backed up; the GPU is deleted. Start with the [Part A → Viv handoff](docs/VIV_HANDOFF.md) for results, artifacts and review decisions. No held-out adaptive-policy improvement is established.

## Start here

- [Part A ready-to-run handoff](docs/PART_A_READY_TO_RUN.md): completed CPU execution tools, remaining Part B inputs and the remote validation runbook.
- [Part A → Viv: results and review handoff](docs/VIV_HANDOFF.md): the completed two-sequence batch, plots, CPU review inputs and what is needed next.
- [Research and implementation plan](docs/RESEARCH_PLAN.md): shared interfaces, experiments, and decision gates.
- [Part A: Tracking execution](docs/PART_A_EXECUTION.md): Point4D integration, safe branching, experiment runs, and instrumentation.
- [Part B: Evaluation and scheduling](docs/PART_B_EVALUATION.md): data, metrics, extension analysis, rules, and conditional learning.
- [Cost-aware scheduler split](docs/SCHEDULER_NEXT.md): the current two-person plan and remaining execution gates.
- [Executable cost protocol](docs/COST_OBJECTIVE.md): validation-selected quality under declared runtime budgets, matched policy-runner timing and separately reported peak memory.
- [PointOdyssey importer](docs/POINTODYSSEY_IMPORT.md): coordinate registration, initial-query checks and explicit three-way manifests; remote-data verification remains required.
- [Learned scheduler experiment](docs/SCHEDULER_EXPERIMENT.md): the earlier accuracy-only plan. Its gate did not pass.
- [AI assistance record](docs/AI_USAGE.md): record of assistance for the course acknowledgement.

- [Course proposal](docs/CS2883R_Project_Proposal.pdf): submitted CS2883R project proposal.
- [Point4D paper](docs/point4d_paper.pdf): original paper PDF.
- [Teacher comments](docs/teacher_comments.txt): feedback on the proposal.

## Project scope

Part A implementation has started: [first baseline commands and current verification status](docs/PART_A_START.md). The [first Thunder smoke run](docs/THUNDER_BASELINE.md) completed; it is an execution check without ground-truth scoring.

Keep Point4D frozen and overlap fixed at eight frames. Initially compare 48- and 64-frame chunks. A shared length can change at every boundary; points within a chunk can still have different context needs. Start with points on one moving object in annotated synthetic video, then test heterogeneous occlusions.

First compare fixed settings and paired choices from identical predicted states. Then compare direct length selection with running 48 and optionally rerunning 64, charging every pass. Train a lightweight scheduler only if the diagnostics show useful, predictable extension benefits. Adaptive overlap, per-point scheduling, and backward recovery are deferred.

Start by reproducing fixed scheduling and measuring whether different intervals actually benefit from different schedules. Preserve upstream code as a pinned external dependency; do not upload datasets, model weights, credentials, or generated videos here.

## Dates

- Proposal: October 30, 2026, 11:59 p.m. America/New_York.
- Presentation: December 2, 2026, in class.
- Final report: December 4, 2026, 11:59 p.m. America/New_York.

## Main reference

[Point4D: Long-range 4D Motion Reconstruction](https://arxiv.org/abs/2609.09145), [paper text](https://arxiv.org/html/2609.09145), [upstream code](https://github.com/point-4d/Point4D).

## Academic use

These documents are an AI-assisted engineering brief, not a submission-ready course proposal. Students must develop the research framing and write their own first drafts of the proposal and report, following the course AI policy. No novelty or performance claim has been established. The students decide their contribution split.
