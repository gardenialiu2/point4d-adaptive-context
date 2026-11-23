# Five-scene fixed-context baseline results

Completed November 23, 2026. Real GPU measurements: all 30 settings completed, with one warmup and three measured repetitions each (90 measured runs). No OOMs or execution failures occurred in the final spatial-sampling sweep. The earlier interrupted motion-ranked attempt remains preserved separately and is not pooled into these results.

## Findings

Fixed64 achieved the lowest equal-scene mean 3D error, 2.912624 source-world units. Fixed128 produced 2.931716: 0.66% higher error, 23.94% longer tracking runtime, and 81.40% more peak allocated memory than fixed64. Longer context is not a monotonic accuracy improvement. No uncertainty claim is made from the small difference between 64 and 128.

Per-scene best lengths differ: indoor animal 48, outdoor animal 96, cnb0215 human 128, egobody human 128, robot 64. This motivates testing adaptive context, but does not establish that any adaptive policy improves accuracy or cost.

## Complete aggregate results

Runtime below is the sum of each scene’s median tracking time, not the wall-clock experiment duration. Error is the equal-weight mean of scene means. Peak memory is the maximum across scenes and measured repetitions. Positive error reduction means improvement against the new same-GPU fixed64 controls.

- **Fixed32**: error 3.047271; runtime 372.05 s (0.999×64); peak allocated/reserved 17.49/21.79 GiB; error reduction vs64 -4.62%.
- **Fixed48**: error 3.018908; runtime 361.37 s (0.971×64); peak allocated/reserved 23.49/30.41 GiB; error reduction vs64 -3.65%.
- **Fixed64**: error 2.912624; runtime 372.26 s (1.000×64); peak allocated/reserved 29.51/33.80 GiB; error reduction vs64 +0.00%.
- **Fixed80**: error 3.010494; runtime 388.71 s (1.044×64); peak allocated/reserved 35.51/43.27 GiB; error reduction vs64 -3.36%.
- **Fixed96**: error 3.066096; runtime 413.98 s (1.112×64); peak allocated/reserved 41.53/47.67 GiB; error reduction vs64 -5.27%.
- **Fixed128**: error 2.931716; runtime 461.38 s (1.239×64); peak allocated/reserved 53.53/61.37 GiB; error reduction vs64 -0.66%.

## Per-scene errors

Lengths are ordered 32, 48, 64, 80, 96, 128. Full per-scene timing, memory and each measured repetition are in the JSON summary.

- **animal_ani10**: 1.923960, 1.864184, 2.048543, 1.947458, 2.098746, 2.005755.
- **animal_ani14**: 2.352880, 2.311636, 1.857460, 1.687034, 1.669163, 1.942238.
- **human_cnb0215**: 0.403442, 0.311892, 0.276637, 0.248540, 0.265233, 0.210172.
- **human_egobody**: 2.572838, 2.538287, 2.620951, 3.222657, 3.298225, 2.332784.
- **robot_r1**: 7.983234, 8.068539, 7.759531, 7.946782, 7.999115, 8.167633.

## Protocol and scope

Five manually selected validation scene families; first 1,000 consecutive frames each; 32 initially spatially sampled points; 294×518; overlap8; seed0; frozen pinned checkpoint; existing scorer. Contexts32/48/64/80/96/128. Each scene stayed on one physical A10080GB. Four workers started concurrently; three finished earlier, leaving less shared-host activity for later GPU0 settings. Runtime comparisons therefore have a concurrency confound and are not isolated latency benchmarks.

The five scenes were chosen for subject/view diversity, not random sampling. One candidate was replaced before inference because its camera matrices failed validation. Point sampling was revised uniformly after a diagnostic result exposed extreme motion-ranked tracks. The final rule was frozen before the reported measurements. This is exploratory validation, not a pristine preregistered or held-out benchmark. The robot retains extreme later-frame annotations, so inspect per-scene results alongside the aggregate. These whole-scene spatial samples differ from the earlier two-clip object-mask pilot and must not be pooled with it.

## Next experiment

Use this frozen cohort and scorer for a controlled comparison of an adaptive-context policy against the fixed baselines, retaining all six fixed lengths and highlighting fixed64 as the lowest observed aggregate error. Record policy overhead as well as tracking runtime and memory. Do not tune the policy on these scenes and then call the same scores held-out generalization. Tune on separate scenes and evaluate on an untouched, declared evaluation set for stronger claims. No new GPU experiment is started by this report.

## Preservation and shutdown

Verified all429 archive payload files,158 final-sweep checksum entries and all90 final prediction arrays locally. The locally regenerated summary exactly matches the remote summary. The archive also retains the interrupted attempt, preparation failures, source snapshots and input/checkpoint identities. Source datasets and weights are excluded.

Archive: `outputs/five-scene-lifecycle/five-scene-cznk3ypw.tar.gz` (48,528,779bytes). SHA-256: `c25571fa0c00d0e4239b04d520b39882a77d0cd544e47b2531392ec4d6973c14`.

Task instance2 / `cznk3ypw` was deleted after verified backup and confirmed absent. Other projects’ instances were untouched. Conservative cumulative cost estimate: $10.8745 (about$10.88), including the earlier$0.392 estimate; this is not an invoice. No task resources remain running.

Files: [summary](../results/five-scene-sweep-summary.json), [audit](../results/five-scene-sweep-audit.json), [shutdown](../results/five-scene-sweep-shutdown.json), [protocol](FIVE_SCENE_SWEEP.md). Figures are saved locally under `results/five-scene-sweep-figures/`. CPU checks:267passed; these are separate from the real GPU measurements above.
