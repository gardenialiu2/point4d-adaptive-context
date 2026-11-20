# AI assistance record

This is a working log, not a finished course acknowledgement. Students should review it, correct it, and describe actual use in their own submission.

## October 24 2026

Tool: OpenAI Codex, in the desktop application.

Assistance provided:

- Reviewed linked literature and searched for related work during brainstorming.
- Discussed the student's proposal to adapt Point4D chunk length and overlap to reduce track loss.
- Suggested risk features, scheduling/controller designs, evaluation controls, and a backward-recovery extension.
- Prepared repository documentation and a handoff brief for an implementation agent.
- Assisted with private GitHub repository setup and collaborator invitation; see the chat/GitHub state for the confirmed outcome.

Human-originated direction: the student proposed addressing Point4D's limitation by predicting chunk duration, and subsequently considering adaptive overlap. The student chose to pursue adaptive scheduling as the core and recovery as the extension after discussion.

No model implementation, experiments, numerical results, or course submission drafts were produced in this preparation stage. Claims of novelty and feasibility remain to be validated.

## November 19 2026

Tool: OpenAI Codex, in the desktop application.

Assistance provided: revised engineering documentation into two unnamed parallel parts, shared interfaces, and baseline/paired-choice experiments. Incorporated instructor feedback supplied by the student about heterogeneous occlusions, synthetic control, and compute-normalized comparisons. The plan compares direct length selection with standard-pass extension rather than assuming either is superior.

The student requested the work split and documentation commit. No tracker code, training, experiments, numerical results, or graded submission drafts were produced in this revision.

## November 19 2026, report outline

Tool: Cursor, Grok.

Assistance provided: prepared an ACM `sigconf` LaTeX outline at `report/main.tex` with the course section order, figure and table placeholders, and the three references already chosen in the proposal. The italic paragraphs are prompts, not report prose. No measured results were entered. Overleaf could not be edited because the browser session was not logged in.

## November 19 2026, Part B scorer

Tool: Cursor, Grok.

Assistance provided: finished the Part B measurement code. Added the shared record format, synthetic manifest, 3D error and survival metrics, confidence features, fixed and confidence policies, command-line scripts, and tests. No Point4D run was executed. No scheduler was trained. The fixture numbers are constructed examples, not measured tracking results.

## November 20 2026, scheduler plan

Tool: Cursor, Grok.

Assistance provided: wrote the two-person plan for the learned scheduler experiment in `docs/SCHEDULER_EXPERIMENT.md`, then updated the action to the three lengths 32, 48, and 64. No model was trained and no Point4D result was produced.

## Future entries

Record the date, tool/model where known, tasks performed, code or analysis produced, human verification, and any writing-polish assistance. Distinguish AI-generated suggestions from student decisions. The proposal and report first drafts must be written by the students under the course policy.
