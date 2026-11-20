# Adaptive temporal context for Point4D

CS2883 final project exploring risk-guided chunk scheduling for long-range 3D point tracking, with recovery after occlusion as an extension.

**Status:** research plan and agent handoff prepared; no implementation or experimental results yet. All proposed improvements are hypotheses.

## Start here

- [Research and implementation plan](docs/RESEARCH_PLAN.md): problem, method, evaluation, milestones, and decision gates.
- [Agent handoff](docs/AGENT_HANDOFF.md): concrete instructions for the next implementation agent.
- [AI assistance record](docs/AI_USAGE.md): record of assistance for the course acknowledgement.
- [Course proposal](docs/CS2883R_Project_Proposal.pdf): submitted CS2883R project proposal.
- [Point4D paper](docs/point4d_paper.pdf): original paper PDF.
- [Teacher comments](docs/teacher_comments.txt): feedback on the proposal.

## Project scope

The core keeps Point4D frozen and learns or designs a lightweight policy that selects chunk length and overlap using tracking-risk signals. The extension tests whether later observations can support backward tracking and correction through an uncertain interval. Neither component guarantees recovery of invisible points.

Start by reproducing fixed scheduling and measuring whether different intervals actually benefit from different schedules. Preserve upstream code as a pinned external dependency; do not upload datasets, model weights, credentials, or generated videos here.

## Dates

- Proposal: October 30, 2026, 11:59 p.m. America/New_York.
- Presentation: December 2, 2026, in class.
- Final report: December 4, 2026, 11:59 p.m. America/New_York.

## Main reference

[Point4D: Long-range 4D Motion Reconstruction](https://arxiv.org/abs/2609.09145), [paper text](https://arxiv.org/html/2609.09145), [upstream code](https://github.com/point-4d/Point4D).

## Academic use

These documents are an AI-assisted engineering brief, not a submission-ready course proposal. Students must develop the research framing and write their own first drafts of the proposal and report, following the course AI policy. No novelty or performance claim has been established. The students decide their contribution split.
