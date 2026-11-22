# Cost-aware scheduler: next work

Updated November 22, 2026. Both students’ histories are preserved on `integration/cost-aware-importer`. The [executable cost protocol](COST_OBJECTIVE.md) supersedes the earlier additive peak-memory proposal in commit `86e989b`; Vivian’s report files are preserved unchanged.

## Settled decision

Choose lowest mean EPE under a primary runtime budget of 1.0× fixed-48, with predeclared secondary budgets 1.25× and 1.5×. Run all comparators through the same policy runner and callbacks, with three measured repetitions per video/configuration. Report allocated/reserved peak memory and failures separately. Do not sum per-step peaks or fit a memory penalty to the pilot clips. Exact aggregation, timing exclusions, provenance and freeze rules are in [COST_OBJECTIVE.md](COST_OBJECTIVE.md) and [cost_objective.json](../configs/cost_objective.json).

Point4D stays frozen, overlap stays eight, and actions stay 32/48/64. All six development triples favor 64 under pure EPE; no accuracy-only classifier is justified by those labels. No operating point or policy has been selected from independent validation data.

## Work split and order

1. **Preparation, CPU only:** Gardenia maintains tracker integration, the corrected importer and source/output integrity. Vivian reviews the scorer and policy configuration requirements. The validation selector and actual-artifact audit path are CPU-tested; neither is a trained scheduler. See [PART_A_READY_TO_RUN.md](PART_A_READY_TO_RUN.md).
2. **Independent data declaration:** agree on scene-family-disjoint train/validation/test manifests, point/frame selection and condition labels. Exclude both pilot families. Freeze candidate policy configurations, random seeds, input signatures and measurement protocol before collection. The importer still needs a representative real-data check remotely.
3. **Runnable policies and records:** Vivian supplies any three-way confidence selector or optional learned inference implementation; fit preprocessing/model only on train. Gardenia has completed the expanded three-way policy gate, RGB-input bridge, study freezer, batch planner and run/score-to-canonical-record adapter; they still need actual remote-data/GPU execution. Learning is optional for the fixed/random/confidence comparison.
4. **New paid session only after approval:** Gardenia runs correctness gates and declared training/validation collection, retaining full pass journals and failures. Both review measurement integrity; Vivian selects validation configurations with the budget selector and freezes hashes/receipt. Do not select from same-state branch costs as if they were complete rollouts.
5. **Held-out execution:** Gardenia runs frozen policies plus fixed-32/48/64 and seeded three-way random through the same runner, backs up tracks/manifests/costs/scores, then deletes the approved instance. Vivian reviews held-out results and produces student-written analysis/report. Report actual test cost ratios without retuning.

## Still missing

Independent real split manifests, frozen three-way confidence settings/implementation, representative real-data importer verification, a passing expanded real-GPU policy gate and matched held-out rollouts. The run/score record adapter and expanded gate implementation are complete and CPU-tested. An optional learned checkpoint depends on adequate training data; it is not required for fixed/random/confidence comparison. The two-scene development batch remains complete and unchanged. No GPU is running and these changes start no paid run.
