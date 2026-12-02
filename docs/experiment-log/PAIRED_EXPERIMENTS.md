# First same-state paired experiment

## What ran

The tracker and policy execution paths passed real-GPU correctness gates on the first120frames/32queries of the annotated robot clip. Stateful fixed48 and fixed64 matched pinned upstream; reverse branch order left incoming states unchanged. The scripted accept/extend check matched fixed48/fixed64 outputs exactly (zero observed trajectory/confidence difference), retained both rejected48 passes, and counted all four attempted passes. Predeclared tolerance was `abs(error) <= 1e-4 + 1e-3*abs(reference)` and was never relaxed.

Then three predeclared cases used the same200frame/32query development clip. Each case constructed a real fixed48 predicted prefix, forked48/64 independently from that identical immutable state, and continued both with fixed48 to frame199. No branch was reset to ground truth.

## Scores

- Boundary40, score frames88–199: error48=1.437641m; error64=0.672373m; benefit=0.765267m.
- Boundary80, score frames128–199: error48=1.666807m; error64=0.864940m; benefit=0.801868m.
- Boundary120, score frames168–199: error48=1.642615m; error64=1.476762m; benefit=0.165853m.

Every comparison uses identical scoring frames and query IDs within that pair. All predictions were finite; all expected valid observations were scored without missing predictions. The24 total pair-collection passes include every reexecuted shared prefix and both candidate/continuation branches; model loading is separate. Full per-pass memory/runtime, branch costs, and scales are retained.

64 had lower error in all three cases. This single-clip batch supplies no case preferring48, so it does not yet establish a useful adaptive scheduler. The scoring intervals differ across boundaries, and cases overlap in one scene; benefit magnitudes are not independent cross-scene evidence. More varied train/validation data is needed before deciding whether to learn a scheduler.

## Source and artifacts

- Correctness gates executed commit `23fa762aadd9f72d934e7ae7a6ee7a28ccf87b43`.
- Pair collection executed `c3ccf9c`; core tracker code is unchanged from the verified version.
- Upstream `4da8153711a4d37afbdea9cdc789db20ac9d3f4a`; checkpoint and dataset revisions/hashes match the original pilot. Recreated ground truth matched the original SHA256 exactly.
- The raw archive `pointodyssey-r4-pairs-artifacts.tar.gz` (removed from the working tree in the repo cleanup; recover it from commit `620ad36` at `results/pointodyssey-r4-pairs-artifacts.tar.gz`) contains all137 verified files, including raw NPZs, event/state IDs, full branch/prefix ledgers, labels, logs, both correctness gates, exact input manifests, dependency freeze, checkpoint identity and approved plan. No weights, original images, ground-truth dataset, or credentials are included.
- Archive SHA256: `23a32fe2931146bb982a0636f52aafd8b0618b214cd573fca6666a2eb18de1f5`.
- `results/r4-pilot/pointodyssey-r4-pairs-summary.json` is the compact scored handoff.

An extra descriptive field in the initial batch declaration was rejected by the strict plan parser before any paired GPU inference. It was removed without changing any boundary, query, endpoint, tolerance or scoring interval. The original failed execution log is retained and a regression test now checks the actual committed declaration.

## What remains for Part A

The real GPU runner, immutable branching, same-state collection and scripted direct/extend execution are now verified on this tested input. This is still not a complete held-out policy study. Part B needs to supply scene-family-disjoint real manifests and validation-frozen confidence settings. A learned policy additionally needs a supported inference adapter, frozen model/checkpoint and feature/normalization metadata if the evidence gate justifies training. The current0.5 confidence threshold remains an untuned placeholder; no learned or held-out improvement is claimed.

Future fixed/random/confidence/learned policy rollouts must use the same held-out scenes and queries, charge rejected passes, and include monitoring/state/serialization costs consistently. Current stateful timing includes CPU overlap snapshot work and is not directly interchangeable with the earlier upstream-only tracking timing. FLOPs remain unmeasured.

## Safe feature handoff

`results/r4-pilot/pointodyssey-r4-pair-features.json` and its companion archive contain previous-accepted features from ONLY the last shared-prefix raw pass and standard-pass features from ONLY the first48candidate raw pass. Real state IDs are checked against pass-completed events. Future continuation and64candidate confidence are not opened or aggregated. Raw source file hashes and explicit untuned configuration are retained. The0.5 threshold is an uncalibrated placeholder, not validation-selected.

`scripts/export_pair_features.py` reproduces this CPU-only handoff from the saved pair directories. Its tests prove that changing future continuation data cannot change the exported features. All84 combined CPU tests passed after these additions.

## Verified shutdown

After the private GitHub backup ref was checked against the local commit, the approved instance `d3pbh4un` was deleted without a snapshot. The API then returned zero total/running instances. The session lasted approximately28 billable minutes, estimated at$0.1633 at the displayed$0.35/hour rate, below the approved$0.70 limit. This is an estimate, not an invoice. No ongoing GPU or snapshot-storage charge remains.
