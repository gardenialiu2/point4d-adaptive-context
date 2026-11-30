# Reuse before new GPU work

Current scope update: mixed-history collection and its extra-data control are deferred. Automatic runtime-budget selection is removed; Gardenia/Vivian own the validation tradeoff. The genuinely new execution list below describes possible work, not authorization to launch a deferred collection.

The redesign extends the existing experiment. It does not require repeating the original tracking collection. This audit precedes any new rental; the current authorized preparation cap remains $10 and no new compute has launched.

## Reuse verified existing material

- The G1 index covers 122 saved attempts with source/run/state identities and branch outputs. Delayed versus all-new labels can be recomputed from saved trajectories and annotations on CPU. Repeating Point4D to change that scoring window would be unnecessary. Keep original98 and completed100 versions separate.
- Vivian already added motion, confidence-drop and overlap-disagreement features and fitted four earlier models. Reuse measured feature rows after matching state/query identities and definitions. Extract only missing or changed fields and genuinely new histories. Preserve the old four models as frozen historical controls; revised labels require separately named refits by Vivian, which do not require new Point4D tracking.
- The scoring-window pilot and data-package smoke check are complete. Their results are label/data diagnostics. They need no new inference merely to reproduce the same calculation.
- At pinned scheduler commit `29b846f974aff4360b9b4291376b5fcbda52a9c3`, `results/occlusion-2026-11-26/summary.json` records 25 completed runs: fixed48 and four learned policies on each of five known stress clips. Retain these as historical/regression results. The older November25 README saying occlusion work had not run is superseded by this November26 result. The two kg views still share a conservative family.
- That branch also contains `results/occlusion_rank.json`, an annotation-derived inventory of 161 clips. Reuse its identities and metadata for discovery/exposure auditing. Its old all-point ranks do not establish ranks for the redesigned 32 frozen evaluation queries. Recover source annotations and rerank those exact queries rather than redoing discovery without reference to this inventory.
- Reuse the frozen Point4D source, checkpoint and existing importer/runner; verify hashes and restore usable saved environment/data instead of redesigning the tracker. Existing snapshot contents and RGB availability still need verification.

## Cases where saved predictions may avoid another GPU run

For unchanged videos, exact source frames, exact query identities, backbone and tracking implementation, complete hashed fixed-baseline predictions can be reused for accuracy. Revised visibility/reappearance metrics can also use complete saved per-frame predictions on CPU. This audit has verified the historical summary, not all heavy-run raw prediction hashes; do not claim those raw artifacts are already restored.

An unchanged historical prediction is not a new run of a changed scheduler. Historical device timings can guide a forecast, but runtime comparisons need a matched reference on the physical GPU used for new policies. Reuse accuracy where valid while measuring only the missing timing scope.

## Genuinely new execution in the full redesign

1. Mixed-history states are absent from the original fixed48-prefix collection. The prepared 48-state job declaration addresses this new experiment. The matched extra-data control needs additional fixed48 states after removing original duplicates; the current same-video declaration has40 eligible states.
2. A scheduler whose choices change generates a different accepted trajectory. Full-policy validation and final rollout measurements cannot be replaced by rescoring old trajectories. Vivian must supply frozen revised policies and the scientific validation grid first.
3. Fresh ordinary and full-video heavy cohorts have no matching historical tracking outputs by definition. Their frozen queries and required baselines need first-time tracking. The previously evaluated five stress clips cannot be relabeled as fresh test families.

## Revised execution order

First finish the saved-artifact/feature identity audit and Vivian's CPU target comparison. Continue independent annotation/RGB/cohort preparation using the existing inventory. Restore or compute only missing artifacts. Keep mixed-history collection behind its contract and one-real-boundary timing gate. Before paid batches, enumerate the actual policies, video durations, already reusable baselines and repetitions; price only that remaining work.

The earlier $150 figure was an unapproved scenario using assumed validation configurations and full-video durations. It is not an established cost or a necessary spend. No new full-project price is claimed by this reuse audit, and required research comparisons are not silently removed to fit a cheaper forecast.
