# Adaptive temporal context for Point4D

CS2883 final project studying when changing chunk length improves long-range 3D point tracking at comparable computation.

**Status:** Everything is on `main`. The development batch is scored, the GPU is off, and no held-out policy has been selected. On two PointOdyssey clips, fixed 32, 48, and 64 and six same-state triples all give 64 the lowest 3D error, so an accuracy-only scheduler is not justified. The agreed next comparison is lowest validation error under a runtime budget of 1.0× fixed 48, with 1.25× and 1.5× declared in advance. Peak memory is reported separately.

## Start here

- [Results handoff](docs/VIV_HANDOFF.md): the two-clip 32/48/64 scores, plots, and what is still missing.
- [Cost protocol](docs/COST_OBJECTIVE.md): how a validation policy is chosen. Runtime is the budget. Memory is reported, not added into the score.
- [Next split](docs/SCHEDULER_NEXT.md): who runs Point4D, who scores, and what has to be frozen before a new GPU session.
- [Scheduler label file](docs/SCHEDULER_LABELS.md): the JSON table `scripts/train_scheduler.py` reads. One row is one boundary.
- [PointOdyssey importer](docs/POINTODYSSEY_IMPORT.md): how a clip becomes a manifest. A real remote check is still required.
- [Ready-to-run tracker notes](docs/PART_A_READY_TO_RUN.md): CPU execution tools and the remote validation runbook.
- [Longer-context sweep](docs/LONG_CONTEXT_SWEEP.md): a prepared, not-yet-run check of fixed 80, 96, and 128 on the same two clips.
- [Research plan](docs/RESEARCH_PLAN.md): the original interfaces and decision gates.
- [AI assistance record](docs/AI_USAGE.md): assistance log for the course acknowledgement.

- [Course proposal](docs/course/CS2883R_Project_Proposal.pdf): submitted CS2883R project proposal.
- [Point4D paper](docs/course/point4d_paper.pdf): original paper PDF.
- [Teacher comments](docs/course/teacher_comments.txt): feedback on the proposal.

## Repository layout

- `src/adaptive_point4d/`: tracker wrapper, policies, scoring, and contracts. `tests/` covers it on CPU.
- `scripts/`: command-line entry points for preparing data, running Point4D, scoring, and fitting schedulers.
- `configs/`: frozen run and policy configurations.
- `report/`: final report source.
- `docs/`: current protocol and handoff notes (linked above).
  - `docs/course/`: proposal, Point4D paper, and teacher comments.
  - `docs/experiment-log/`: dated plans and write-ups from each GPU session, kept for the record.
- `results/`: scored outputs. Dated folders hold one batch each. `r4-pilot/`, `two-scenes-threeway/`, and `occlusion/` hold the early development runs, and `checks/` holds pipeline and readiness checks. Older JSON records may still cite these files at their previous top-level `results/` paths.

## What is on main

Point4D stays frozen. Overlap stays at eight frames. The scheduler may choose only 32, 48, or 64. The first chunk of a video is fixed. Later boundaries can change length. Adaptive overlap, a separate length for every point, and backward repair stay out.

The tracker can save an incoming state, run 32, 48, and 64 from that state, and continue each branch to the same endpoint. `scripts/run_policy.py` can replay a fixed, random, or confidence policy and keep rejected passes in the cost ledger. Scored development outputs are in `results/`, including `pointodyssey-two-scenes-threeway-summary.json`. The two clips, `r4_new_f` and `scene_d78_0318_3rd`, stay development data.

`scripts/train_scheduler.py` fits four CPU models once a label file exists: a linear regressor, a small network, the same network with the previous two chunks, and a depth-3 decision tree on that history. They predict the 3D error of each length. No real label file has been trained, and the fit does not need a GPU. The earlier accuracy-only plan is in [SCHEDULER_EXPERIMENT.md](docs/SCHEDULER_EXPERIMENT.md). Its gate did not pass.

Datasets, weights, credentials, and generated videos stay out of git. Upstream Point4D stays a pinned external dependency.

## Dates

- Proposal: October 30, 2026, 11:59 p.m. America/New_York.
- Presentation: December 2, 2026, in class.
- Final report: December 4, 2026, 11:59 p.m. America/New_York.

## Main reference

[Point4D: Long-range 4D Motion Reconstruction](https://arxiv.org/abs/2609.09145), [paper text](https://arxiv.org/html/2609.09145), [upstream code](https://github.com/point-4d/Point4D).

## Academic use

These documents are an AI-assisted engineering brief, not a submission-ready course proposal. Students must develop the research framing and write their own first drafts of the proposal and report, following the course AI policy. No novelty or performance claim has been established. The students decide their contribution split.
