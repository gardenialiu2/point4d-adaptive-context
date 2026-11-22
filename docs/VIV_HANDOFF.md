# Part A → Viv: results and review handoff

Updated November 22, 2026. The combined implementation is on **`integration/cost-aware-importer`**, preserving Part A `43039ce` and Vivian’s `86e989b` as ancestors. Main (`7241331`), both source branches, the original baseline checkout and the older experiment branch are preserved.

November 21 implementation update: the [historical review](VIV_PUSH_REVIEW.md) captures the original importer failures. The integration branch fixes world-to-first-camera conversion, initial query eligibility/pixel scaling, new-only output creation and explicit 32/48/64 opt-in. The [cost protocol](COST_OBJECTIVE.md) settles runtime-budget selection with memory reported separately; the CPU selector enforces its validation-record contract. These changes still need a representative remote-data importer check and the later policy execution gates. Vivian’s report files are unchanged.

November 22 engineering update: [the execution runbook](PART_A_READY_TO_RUN.md) now includes the finished RGB bridge/study freezer, expanded policy verification harness, batch command planner, separate warmup/repeat measurements, actual-artifact auditor and track/schedule visualizer. These are CPU-tested tools; independent real inputs, a runnable three-way confidence policy and real-GPU verification/held-out collection are still needed. No new paid instance was created.

**The current development batch is complete.** We ran fixed 32/48/64 on two clips and collected six same-state triples. 64 has the lowest mean 3D error on both full clips and all six triples. The current plan's action-variation gate therefore does not pass. No scheduler was trained, no confidence threshold was tuned, and no held-out policy result is claimed.

**What needs your review:** the scoring protocol, what these pilot results establish, the corrected importer and the independent-data/policy plan for the declared runtime-budget comparison. No GPU setup or new paid run is needed to review this handoff.

Review update: the [CPU completion audit](../results/part-a-completion-review.json) has revalidated the six saved triple contracts, both three-length tracker gates and the earlier four-case real-GPU policy verification. It found no stored-result integrity blocker. The [Part A checklist](PART_A_EXECUTION.md#current-completion-status-november-20-2026) now separates completed development work from the expanded policy gate and held-out runs that remain.

## Open these first

1. [Fixed-baseline accuracy, tracking time and memory figure](../results/development-figures/fixed_baseline_tradeoffs.png) ([PDF](../results/development-figures/fixed_baseline_tradeoffs.pdf)). Relative to 48, 64 reduces EPE by 47.83% on the robot but 4.53% on the person. It used 25.59% more peak allocated memory and took 6.41%/6.06% more tracking time in these single measured repeats.
2. [Same-state diagnostic figure](../results/development-figures/same_state_diagnostics.png) ([PDF](../results/development-figures/same_state_diagnostics.pdf)).64 wins all six cases.32 beats 48 at two robot boundaries but never beats 64 here. These are counterfactual branch diagnostics, not deployed policy rollouts.
3. [Audited score/cost summary](../results/pointodyssey-two-scenes-threeway-summary.json) and [current readiness record](../results/policy-pipeline-readiness.json). All scores, IDs, coverage and complete pass costs are available; there is no need to reconstruct ground truth just to review the existing measurements.

## What actually ran

- PointOdyssey sample `r4_new_f` and `scene_d78_0318_3rd`, first 200 frames, 32 initially visible/valid spatially sampled points per clip, input 294×518, overlap 8, seed 0. Both are **development/train** assignments; official sample split and pretrained-model exposure are not established.
- The original robot region was preserved. The second clip uses the standing person's torso mask, BGR 63,38,217. Only 3 of 32 person points move more than 5 cm over the clip, versus all 32 robot points; these are not matched-motion controlled examples. Selection was frozen before prediction errors were observed.
- Six full fixed baselines, one warmup each. On each clip's first 120 frames, stateful fixed 32/48/64 matched pinned upstream and branch-order isolation passed at the original `atol=1e-4,rtol=1e-3` tolerance.
- Three predicted-prefix boundaries per clip: 40,80,120. Each independently forks 32/48/64, then continues every branch with fixed 48 to frame 199. Common scoring intervals within a triple are 88–199, 128–199 and 168–199 respectively. Prefixes are predicted, never reset to ground truth.
- GPU execution source: `6604083`. Upstream/checkpoint/dataset revisions, environment freeze, exact preparation reports, query IDs and ground-truth hashes are retained. The detailed [execution record](THREE_WAY_PREP.md#completed-two-sequence-development-batch) has the full provenance.

## Review decisions

- [ ] **Confirm the evaluation protocol.** Existing Part B metrics were reused. World tracks are transformed once into the first camera frame; the scorer fits one median norm-ratio scale per scoring set/branch. Confirm that this alignment and the EPE/APD/survival/post-reappearance metrics match the intended benchmark. The existing `n_reappearance_events` field counts expanded scoring samples, not unique transitions. Incomplete/nonfinite branches are explicitly ineligible for hindsight selection; all branches in this batch are eligible.
- [ ] **Record the evidence-gate outcome.** All six pure-error labels are 64. Do not fit an accuracy-only selector to these constant labels and present it as a useful learned policy. There are two scenes with overlapping temporal rows. The earlier three robot 48/64 pairs overlap these same robot boundaries; they are not three additional independent examples. Direct and standard-pass feature rows are separate decision timings for the same six states.
- [x] **Declare the cost protocol before more runs.** Minimize per-video mean EPE at runtime budgets 1.0× (primary), 1.25× and 1.5× fixed-48 through the same runner, with three repetitions. Peak memory is reported separately; no additive peak penalty is fit. See [COST_OBJECTIVE.md](COST_OBJECTIVE.md). Independent validation has not yet selected a policy or operating point; these pilot clips remain excluded. FLOPs remain unmeasured.

If continuing the adaptive comparison, the next data plan needs independent scene families for train/validation/test and predeclared motion/occlusion conditions and point selection. Current clips stay in development. Frozen confidence settings or a justified learned policy come after that evidence/validation step.

## Ready for Part B to consume

- [Raw result archive](../results/pointodyssey-two-scenes-threeway-artifacts.tar.gz): approximately 16.8 MB; 277 checksummed payload files plus the checksum manifest. Extraction produces `outputs/session-3/`. Read `execution.json`, `baselines/`, `triples/`, `input-manifests/` and the per-pass journals/ledgers. Original images, real ground-truth datasets, weights and credentials are excluded. Re-scoring against real ground truth requires reconstructing the pinned public data remotely; saved scores and GT hashes are already included.
- [Feature index](../results/pointodyssey-two-scenes-threeway-features.json) and [feature archive](../results/pointodyssey-two-scenes-threeway-features.tar.gz): six direct and six standard-pass `confidence-v1` rows, with actual state IDs and raw/config hashes. Extraction produces `triple-features/`. Direct features read only the last shared-prefix pass; standard-pass features read only the first 48 candidate.32/64 candidate and future-continuation predictions are excluded. Threshold 0.5 and lower-quantile 0.25 are explicitly untuned feature settings, not a frozen three-way confidence policy.
- Version 0.2 `SequenceManifest`/`ChunkResult`/`TripleRecord` and three-way collection/scoring are implemented. Legacy 0.1 artifacts remain supported. Existing confidence selectors still choose 48/64; new three-way random execution is CPU-tested. Three-way confidence/learned selectors are not supplied, and the expanded three-way policy harness is implemented but still needs a real-GPU pass.
- [Validation record](../results/pointodyssey-two-scenes-threeway-validation.json):134 CPU tests passed;122 prediction NPZ files are finite; all 277 payload hashes and 36 feature-file hashes verified. Robot 48/64 predictions reproduce the earlier saved files byte-for-byte.

For a local read-only checkout without changing current work:

```sh
git fetch origin
git worktree add --detach ../point4d-part-a-review origin/integration/cost-aware-importer
```

After extracting the raw archive into a new directory, the summary audit is CPU-only:

```sh
python3 scripts/summarize_session3.py --session-output NEW_REVIEW/outputs/session-3 --out NEW_SUMMARY.json
```

## What to hand back to Part A

First, a review of the scoring protocol and the independent-data/candidate-policy declaration for the settled cost objective. If proceeding, provide the scene-family-disjoint manifest/protocol and collection declaration. Before final held-out rollouts, provide validation-frozen policy settings, decision timing (`previous_accepted` or `standard_pass`), feature/preprocessing versions and a runnable inference loader/checkpoint if learning is supported. Policy inference must not read ground truth; rejected 48 passes remain charged.

The next objective is declared in [COST_OBJECTIVE.md](COST_OBJECTIVE.md) and enforced by `scripts/select_validation_policy.py` on canonical validation records. The raw run/score adapter is implemented at `scripts/audit_validation_records.py`; it recomputes scores and checks actual artifact/source/input identities before canonical selection. It has only synthetic end-to-end validation so far. Current upstream-only baseline times cannot serve as the future policy-execution reference. A fixed/random/confidence comparison does not require a learned model. See [SCHEDULER_NEXT.md](SCHEDULER_NEXT.md) for the concrete remaining work split.

Scoring cross-check: the [Point4D paper, §4.1 and Appendix A](https://arxiv.org/html/2609.09145), uses median-scale alignment and a single global scale for long-video evaluation. This supports the broad global-scale convention. Our median norm-ratio estimator, selected point sets and per-diagnostic scoring intervals remain explicitly documented choices; exact published-benchmark parity is not certified. The pinned public release has inference/demo code but no benchmark evaluator to compare directly. Existing scores were preserved.

Part A's current tracker integration and development collection are complete. The remaining execution step is the matched held-out policy comparison after those inputs are ready and a new compute budget is approved.

**GPU status:** instance `tex976dh` was deleted without a snapshot after the raw archive and source history were verified on private GitHub. Thunder confirmed zero instances. Estimated session cost $0.245 against the approved $0.70 limit; see the [shutdown receipt](../results/thunder-session-3-shutdown.json). There is no running instance to connect to for this review.
