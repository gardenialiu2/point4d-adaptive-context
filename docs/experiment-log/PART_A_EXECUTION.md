# Part A: Tracking execution and experiment runner

## What this part builds

The system that runs frozen Point4D with a chosen chunk schedule and saves reliable predictions and computation measurements. Part A owns execution and state; [Part B](PART_B_EVALUATION.md) owns scoring and action selection. Shared interfaces are in [RESEARCH_PLAN.md](RESEARCH_PLAN.md).

## Current completion status, November 22, 2026

The original tasks below describe the initial 48/64 scope; the implemented development study now also includes 32. The [CPU completion review](../../results/checks/part-a-completion-review.json) rechecked the saved evidence without starting a GPU or changing scores.

- **Tasks 1–5: complete for the tested development batch.** Pinned setup, real inference, indexed exports, state handoff, immutable branching and six fixed baselines/six scored triples across two scenes are backed up. Three-length tracker correctness passed on both tested 120-frame inputs. This is development coverage, not general held-out completion.
- **Task 6: CPU execution tooling complete; real expanded checks pending.** The harness now adds fixed32, scripted shortening, seeded three-way direct/inspect random, independent predicted-state schedule replay and fresh deterministic reruns. It preserves the four-case legacy default. The old legacy paths passed a real-GPU check; the expanded harness has only CPU control-flow verification so far. A runnable three-way confidence selector/settings still needs to come from Part B. A learned model is optional.
- **Task 7: execution preparation complete; final held-out experiment outstanding.** The input bridge, frozen split validator, command planner, warmup/repeat provenance, raw-artifact-to-budget-selector audit and track/schedule visualizer are implemented and CPU-tested. Representative diagnostics from saved development predictions are available. Complete independent-scene held-out rollouts still require Part B candidate settings/manifests and a fresh approved GPU session. Keep actual schedules, rejected passes, failures, costs and visualizations; include learned policies only if justified.

For the final timing comparison, run fixed comparators through `run_policy.py` as well. Its full execution wall time includes state handling/monitoring/raw-pass callbacks; the earlier upstream-only tracking times have a different scope. Keep loading/warmup separate and charge inspect/retry work consistently. FLOPs remain unmeasured.

The remaining CPU engineering has been implemented; see [PART_A_READY_TO_RUN.md](PART_A_READY_TO_RUN.md) for executable commands and remaining data/policy inputs. The final real-GPU gates and held-out rollouts require new compute approval. The current pure-error labels are all 64, so a learned classifier is not required or justified by this batch. See [Viv's handoff](VIV_HANDOFF.md) for the review inputs.

## Tasks in order

1. Verify GPU/VRAM, upstream dependencies and checkpoint; pin versions and run a real tiny baseline. Confirm 48/64 feasibility and record runtime, precision, memory, and outputs.
2. Accept the shared sequence manifest and export frame/query-indexed predictions and confidence with coordinate metadata. Deliver a real fixture to Part B early.
3. Expose chunk execution, predicted incoming state, alignment, same-time query transfer, original appearance reuse, and accepted-state continuation. Reproduce upstream fixed scheduling before changing the loop.
4. Implement immutable state snapshots and independent candidate branches. Separate inference from commitment; rejected candidates cannot mutate accepted state. Resolve provisional overlap and terminal windows consistently.
5. Run fixed 48/64 and paired choices on Part B's manifests. Continue both choices with the common fixed policy to the agreed endpoint. Export raw predictions and costs; Part B generates labels.
6. Execute Part B's policies in both modes: select 48/64 before inference, or inspect 48 and optionally rerun 64 from the saved state. No ground-truth decisions or boundary resets.
7. Run frozen policies on complete held-out videos. Export actual window timelines, full cost ledgers, failures, and representative tracking visualizations.

## Proposed owned files

- `src/adaptive_point4d/backbone.py`, `handoff.py`, `runner.py`.
- `scripts/run_baseline.py`, `sweep_schedules.py`, `collect_pairs.py`, `run_policy.py`.
- Execution configs, environment records, profiling, and state/integration checks.

Create modules as needed after upstream feasibility is validated. Keep external source, data, weights, large predictions, and generated media in ignored storage.

## Parallel work and handoffs

Start immediately with GPU setup, baseline execution, instrumentation, and chunk-loop inspection. Use an agreed tiny manifest fixture while Part B prepares real manifests.

Receive: sequence/split/query manifests, scoring endpoint/protocol, feature extraction, and callable policies/configs.

Deliver: real baseline fixture, fixed-policy predictions, independent paired outputs with matching state/frame/query IDs, actual schedules, per-call/whole-run cost records, and policy execution commands.

## Completion checks

Check timestamps, transforms, coverage/progress, terminal windows, branch isolation, identical incoming state, and baseline reproduction; then run a real-model smoke test. Include all discarded passes and continuation in measured costs and document FLOP profiling limitations.

First deliverable: one real baseline Part B can score. First joint finding: fixed 48/64 and paired-choice results. A learned controller is not required for either milestone.
