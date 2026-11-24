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

## Part A implementation start (November 19 2026)

OpenAI Codex inspected the execution environment and upstream Point4D source, pinned the upstream revision, and implemented hardware preflight, input validation, a frozen fixed-schedule adapter, baseline export, and a checkpoint-download helper. Added local input/CLI checks and setup notes. The student supplied Thunder GPU availability and selected SSH access. No Thunder connection, checkpoint download, Point4D inference, tracking accuracy, or compute improvement has been verified in this session. Local checks exercise input handling and command behavior, not model performance.

## Thunder execution (November 19, 2026 America/New_York)

OpenAI Codex verified browser controls and the signed-in console, checked organization/workspace selectors, and created one RTX A6000 instance only after the student approved its displayed $0.35/hour cost. The student separately approved a dedicated named API token and SSH key; credentials were stored outside the repository. Codex preserved GitHub reference documents and the local baseline by merging both histories on a separate local branch; no push occurred.

Codex inspected remote hardware, created an isolated Python 3.10/Torch 2.6 CUDA 12.4 environment, documented upstream OpenCV pin/headless corrections, downloaded weights only on Thunder, ran the fixed-48 smoke test, and inspected real output arrays and the run manifest. Measured tracking runtime was 14.341 seconds; peak allocated/reserved CUDA memory was 23.486/27.332 GiB. The 88-frame, two-query smoke test had finite predictions and matching planned/actual windows. No accuracy metric, fixed-64 run, scheduler training, or graded submission prose was produced. Source/provenance records and small output files were saved for student review and Part B handoff.

## November 19 2026, report outline

Tool: Cursor, Grok.

Assistance provided: prepared an ACM `sigconf` LaTeX outline at `report/main.tex` with the course section order, figure and table placeholders, and the three references already chosen in the proposal. The italic paragraphs are prompts, not report prose. No measured results were entered. Overleaf could not be edited because the browser session was not logged in.

## November 19 2026, Part B scorer

Tool: Cursor, Grok.

Assistance provided: finished the Part B measurement code. Added the shared record format, synthetic manifest, 3D error and survival metrics, confidence features, fixed and confidence policies, command-line scripts, and tests. No Point4D run was executed. No scheduler was trained. The fixture numbers are constructed examples, not measured tracking results.

## Annotated pilot and parallel Part A implementation

OpenAI Codex integrated the collaborator's Part B contracts/scorer while preserving both Git histories, prepared a development-only PointOdyssey robot clip, validated world-to-camera projection and exact point/frame identities, and executed/scored fixed48 and fixed64 with one warmup each on the approved A6000. Actual measurements and limitations are in REAL_EXPERIMENTS.md and results/pointodyssey-r4-200-pilot.json. Original Part B scoring semantics were retained; the post-event count-field caveat is documented.

At the student's explicit request, three subagents implemented immutable tracker snapshots, paired collection, and policy execution. The combined 52 CPU tests pass; those new execution paths remain GPU-unverified. No scheduler was trained and no held-out policy experiment was claimed. Results and source were backed up with checksums before the requested GPU shutdown. No graded report prose was produced. The student later explicitly requested a cloud copy, authorizing publication of code and the small predicted-result archive to the existing private GitHub repository on a separate branch. Weights, datasets, and credentials were excluded.
## November 20 2026, scheduler plan

Tool: Cursor, Grok.

Assistance provided: wrote the two-person plan for the learned scheduler experiment in `docs/SCHEDULER_EXPERIMENT.md`, then updated the action to the three lengths 32, 48, and 64. No model was trained and no Point4D result was produced.

## Latest scorer audit and approved shutdown

At the student's request, fetched Viv's latest main and confirmed the metric implementation and scoring CLI match the original GPU scoring run byte-for-byte. Verified score hashes, raw-prediction/export equality, exact frame/query coverage and measured costs, and saved the grading audit. No new inference or ground-truth evaluation was performed after shutdown. The student explicitly approved deleting instance0 without a snapshot after private GitHub/local backup verification; the console then showed zero instances. No ongoing GPU or snapshot-storage charge was added.

## Real GPU state/policy verification and paired collection

With explicit student approval for one A6000 session capped at2hours/$0.70, Codex restored the exact pinned environment/data/checkpoint on Thunder, ran strict real-GPU tracker/branch/policy correctness gates, and collected/scored three predeclared same-state48/64 cases. Both fixed settings matched upstream and scripted accept/extend paths exactly on the tested120frame input; the three200frame development pairs all favored64 under the existing scorer. No tolerance was relaxed and no scheduler was trained. More diverse scene-family-disjoint manifests and frozen policies remain necessary.

Subagents prepared bounded verification/batch code and a raw-pass-only confidence handoff to avoid future-continuation feature leakage. Codex corrected an initial plan-schema metadata mismatch before paired inference and retained the log. All137 experiment files were checksum-verified locally before private GitHub publication and the approved no-snapshot GPU shutdown. Weights and datasets stayed off the laptop and out of GitHub. These are engineering records, not graded report prose.

## Paired-batch backup and shutdown confirmation

Published code, raw paired/correctness artifacts, scores, and stage-scoped confidence features to the private part-a/experiments branch. Verified the remote Git ref and all137 local file hashes. Deleted the approved d3pbh4un instance through Thunder's API and verified zero total/running instances. No snapshot was created. Estimated compute cost was$0.1633 against the explicitly approved$0.70 cap. The final combined CPU suite passed84 tests. Held-out/frozen-policy requirements remain documented; no claim that the entire research study is complete.

## CPU preparation for the expanded three-length plan

Codex fetched and preserved Viv's main commit7241331, then checked its actual scoring/label CLI on the supplied constructed fixture. No new real data was scored in this check. At the student's request for continued parallel work, subagents prepared explicit version0.2 contracts,32/48/64 branching/scoring, fixed32 and three-way random execution, and an expanded GPU correctness harness on a separate `part-a/three-way-prep` branch. All119 local tests passed; legacy48/64 defaults and artifacts remain compatible. The32frame path has not run on a GPU. No confidence thresholds were tuned, no learned policy was trained, and no new paid instance was created. This is code and handoff documentation, not a student report draft. Remaining data, validation and model requirements are recorded in `THREE_WAY_PREP.md`.

## Bounded multi-sequence development proposal

At the student's request, Codex prepared a concrete two-sequence development plan with six fixed32/48/64 runs and six same-state triples, declared boundaries, matching scoring intervals, validation gates, artifact requirements and a proposed120minute/$0.70 A6000 limit. Checked public dataset-file sizes and official Thunder pricing. The plan distinguishes development work from a later scene-family-disjoint held-out study. Updated non-robot object metadata naming while preserving historical robot labels. No new GPU was created, no dataset or weights were downloaded locally, and no new result or trained policy was produced.

## Three-way feature handoff during the approved session

After the student approved the new two-hour/$0.70 A6000 batch, Codex prepared a CPU-only triple feature exporter in parallel with remote setup. It reads only the last shared-prefix raw pass for direct features and the first48candidate raw pass for standard-pass features, checks actual state/frame identities, and records raw/config hashes. Tests prove that future32/64/continuation predictions cannot change these exports. All127 local tests passed and an independent read-only review found no actionable issue. This helper does not fit a policy or read annotations. GPU execution remains pinned separately to commit6604083; this entry records the feature-helper implementation, not a completed GPU result.

## Approved two-sequence three-length execution and backup

With explicit student approval of one new A6000 session capped at2hours/$0.70, Codex used the previously approved API/SSH access because browser controls were unavailable. Verified live pricing/workspace/hardware, restored pinned sources/environment/weights/data remotely, identified and froze the second clip's initial foreground-person mask, and ran strict real-GPU32/48/64tracker/branch checks on both clips. Corrected a rejected obsolete template and initial restoration-directory error before inference, retaining logs. Executed/scored six200frame fixed baselines with warmups and six common-state triples.64had lowest EPE on both clips and every triple, so the plan's action-label variation gate failed; no scheduler was trained or threshold tuned.

Subagents prepared a CPU result audit and availability-correct feature exporter; all134local tests passed. All277experiment files were checksum-verified,122prediction NPZ files were finite, and robot48/64predictions reproduced the earlier files byte-for-byte. Full raw results and both students' reachable source histories were verified on private GitHub before deleting only the approvedtex976dh instance without a snapshot. Thunder returned zero instances; estimated compute cost$0.245/42billable minutes. The summary and12feature rows were generated locally without additional GPU inference; feature export completed after shutdown. Weights and real datasets remained off the laptop and out of GitHub. Outputs are engineering records, not graded report prose; no held-out policy improvement is claimed.

## Local development figures and descriptive tradeoffs

At the student's request for next steps, Codex generated and visually checked descriptive PNG/PDF figures using only the audited saved summary. Recorded source/script/figure hashes and relative fixed64-versus48 error, runtime and allocated-memory differences. The plots distinguish baseline measurements from same-state hindsight diagnostics, retain the two-development-scene limitation and single-repeat timing scope, and make no adaptive-policy claim. No threshold, cost penalty or learned model was fitted, no new GPU was created, and no student report draft was written. The next protocol decision is a predeclared accuracy/cost objective and independent validation/test data if continuing the adaptive comparison.

## Part A to Part B review handoff

At the student's explicit request, Codex prepared and published `docs/VIV_HANDOFF.md` with links to the measured results, figures, raw/feature archives and validation/shutdown records. The handoff identifies the scoring-protocol, evidence-gate and next-objective decisions; separates completed development collection from remaining held-out policy execution; and gives a safe separate-worktree review path. Updated branch README/agent-handoff navigation. No collaborator message was sent, no GPU started, and no new experiment, tuning or report draft was produced.

## CPU review of completion and evaluation scope

At the student's request, Codex reviewed saved triple contracts, tracker GPU reports, the earlier policy GPU report and current source against the Part A task list. Confirmed development tasks 1–5 on tested inputs and identified expanded policy verification and whole-video held-out execution/visualizations as remaining. Cross-checked the paper's broad global-scale convention and the pinned upstream tree; exact benchmark parity remains unverified. Added the same-runner timing requirement and clarified that a fixed/random/confidence comparison need not wait for a learned model. No GPU, rescoring, threshold fitting or report drafting occurred; original scores remain unchanged.

## November 21 review of collaborator changes

At the student's request, Codex fetched Vivian's new evaluation branch into an isolated detached worktree. Its 128 existing tests passed. Read-only subagents independently reviewed the importer and cost-aware plan; tiny synthetic local reproductions confirmed coordinate/query/overwrite issues, and saved ledgers exposed the difference between candidate, continuation and deployed peak-memory scopes. Recorded exact source links, reproduction outputs and integration/report status in `VIV_PUSH_REVIEW.md`. No collaborator source or report text was changed, no branch was merged, no penalty/policy was fitted, and no GPU or real-data download occurred.

## November 20 2026, cost-aware scheduler decision

Tool: Cursor, Grok.

Assistance provided: recorded the decision not to train an accuracy-only scheduler, wrote the two-person cost-aware split in `docs/SCHEDULER_NEXT.md`, and revised the Overleaf report from the two-clip 32/48/64 measurements. No new Point4D run was launched and no penalty weight was fit.

## November 21 importer repair and executable cost protocol

At the student’s request to fix the importer and settle the protocol, Codex combined Part A and Vivian’s evaluation branch on a separate integration branch, preserving both histories and report files. Parallel agents repaired the importer and implemented a validation-only runtime-budget selector with synthetic regression tests. The declared primary budget is 1.0 times matched fixed-48 policy-execution wall time, with secondary budgets 1.25 and 1.5, three measured repetitions, equal-video EPE weighting and separately reported peak memory/failures. No cost penalty was fit to the pilots. The selector consumes canonical records; a real run/score adapter, independent manifests and real policy execution gates remain future work.

Root reviewed the combined changes and documented the exact timing scope, split/freeze rules and remaining work. Existing raw archives and the tested preparation script were preserved. No real dataset/weights were downloaded, GPU started, validation policy selected, learned scheduler trained or report prose drafted. Final test and integrity evidence is recorded in `results/importer-cost-protocol-validation.json`.

## November 22 remaining Part A CPU engineering

At the student's request to finish Part A, Codex fetched current collaborator references and completed the remaining local execution tools in parallel. Expanded the policy GPU harness with explicit three-way fixed/shorten/random cases, independently declared schedules and accepted-state replay, repeated-run checks and full discarded-pass accounting while retaining legacy defaults/tolerances. Added a corrected-importer-to-RGB loader bridge, whole-study family/split/hash validation, study freezer and deterministic batch-command planner. Added actual producer measurement provenance, same-policy warmups and repeated-run identities, plus an artifact auditor that reconstructs/checks saved outputs and recomputes the existing Part B score before canonical budget selection. No scoring formula or tracking math was changed.

Generated and visually checked 3D-track/native-confidence/window diagnostics from the existing robot/person fixed48 predictions; no ground truth/images were loaded or new accuracy calculated for these figures. Read-only peer review caught planner threshold-override, visual configuration-identity and output-symlink issues, all repaired with regressions. Updated the execution handoff with the actual commands and remaining Part B inputs. Final tests and source/archive checks are recorded in `results/part-a-engineering-completion.json`. A read-only Thunder check returned zero instances. No paid compute, real datasets/weights, training, policy tuning or student report prose was produced; final expanded real-GPU gates and held-out experiments remain unrun.

## November 23 six-length CPU integration

At Gardenia's request, Codex created a separate integration worktree, merged the
collector and six-length scheduler branches, resolved their contract/constants
conflicts, and added CPU integration tests for synthetic artifact export,
four-model CLI training, checkpoint loading, and learned policy execution.
Tests guard against annotation/label access during inference and reject test
rows in training. All synthetic results remain unmeasured. Documented remaining
runtime-objective, baseline-policy, selection, and row-availability gaps in
`docs/SIX_LENGTH_INTEGRATION.md`. No GPU jobs or active agent worktrees were
modified; no research performance claims or student report prose were produced.

## November 23 downstream continuation

At Gardenia's request to continue work not owned by another agent, Codex checked
the collection and integration sessions and the separate local checkouts. The
collector reported data preparation for a restart, with no new label collection
yet, and retains ownership of collection and backups. Codex integrated its
committed canonical pilot-family exclusion fix (`f963ab2` as `67555c0`) into the
integration branch and ran 31 affected scheduler, export, integration, and
executor tests, all passing. Uncommitted collector backup/provenance work was
inspected read-only and left in its checkout. Updated the handoff with current
ownership and the measured-data prerequisite. No research model was trained,
validation setting selected, paid compute launched, or student report drafted.

## Future entries

November 23 publication: Gardenia authorized publishing the completed integration
branch as part of the report follow-up. Normal Git fetch/push failed due to local
SSH/network authentication, and the CLI token was unavailable. Codex used the
connected GitHub app to publish the exact local file tree on a new
`integration/six-length-cpu` branch. All 55 changed blobs were hash-checked; remote
tree `d1ec556a2cb4063d12ed6ff01eb0ed601d0e1cda` exactly matched local commit
`689ca0acb92c79bb53573e9ee5b4c79d71248cc0`. Initial snapshot commit
`ae5ef30fb13cbe425ce7b5db96958752460a2049` retains main, collector and six-length
scheduler histories as parents. Read-back checks verified report source,
validation implementation and the baseline figure. API snapshot commit IDs
differ from the original local integration commit IDs. Existing main and agent
branches were not moved. No datasets, model weights or credentials were added.

November 23 report figures and review: at Gardenia's request, Codex added a
reproducible Matplotlib figure builder, per-scene baseline error/runtime plots,
and a method schematic to the existing LaTeX report. Runtime bars show observed
min/max over three repetitions, not confidence intervals; variability was computed
from the saved timing lists without inference or rescoring. Added the limitation
that fixed-48-prefix labels need not cover states reached by adaptive rollouts.
Checked all ten bibliography entries and retained related-work claims against
primary paper/proceedings pages; removed blanket claims about prior methods'
fixed architectural windows and clarified LoGeR's learned memory and variable
chunk sizes. Official published URLs and a scoped citation audit are retained.
Rendered both generated figure PDFs with Poppler and visually checked them.
The full integrated CPU suite passed 312 tests with three dependency deprecation
warnings in 75.41 seconds before these report-only changes. LaTeX structure,
figure references, citation keys and displayed measurements passed source checks.
The full report still cannot compile locally because Tectonic's uncached TeX
bundle is unreachable, so its page count/layout is unverified. Abstract,
conclusion and personal contributions remain student-writing prompts. No research
model fitting, validation selection, new GPU run or Overleaf edit occurred.

November 23 LaTeX update: at Gardenia's explicit request, Codex revised the existing
`report/main.tex` with factual descriptions of the implemented six-length
policies, causal features, same-state label collection, runtime objective and
validation/audit protocol. Replaced the obsolete blank results table with the
saved two-clip pilot measurements and five-scene exploratory fixed-context sweep,
retaining their separate timing/sampling scopes and limitations. Copied the
existing small five-scene summary/audit JSON files read-only from the sweep
checkout and recorded source hashes and checks in `report/evidence.json`.
All 12 displayed numerical rows, three percentage comparisons, and five
per-scene best lengths were checked against those files. LaTeX braces,
environments, internal references and bibliography keys passed structural checks.
The bundled Tectonic compiler could not download its uncached TeX bundle, so no
PDF or rendered page-limit verification is claimed. Existing related-work claims
and citations were preserved without a fresh literature review. The abstract,
conclusion, contribution assignments and student interpretation remain unfinished.
No new inference, rescoring, research fitting or policy selection occurred. This
was a local repository edit; Overleaf was not changed.

November 23 follow-up: at Gardenia's request, Codex implemented a train-calibrated
runtime penalty for deployment, six-length fixed/random/confidence comparators,
causal-history alignment, immutable validation candidate enumeration, and raw
rollout auditing followed by budget selection and deployment receipts. Added
CPU and mock-CUDA end-to-end tests. CLI training now fixes lambda to zero and
leaves deployment selection pending actual validation rollouts. No collection
process, research GPU, measured training artifact or test set was changed.

Record the date, tool/model where known, tasks performed, code or analysis produced, human verification, and any writing-polish assistance. Distinguish AI-generated suggestions from student decisions. The proposal and report first drafts must be written by the students under the course policy.
