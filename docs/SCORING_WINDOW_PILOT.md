# Point4D scoring-window pilot

Completed November 29, 2026. This is a saved-data sensitivity check, not a new scheduler evaluation.

## What to say if asked

> We started scoring after the longest candidate chunk to measure the later effects of that decision on a common interval. Scoring all new frames would also be reasonable. We checked both choices using the six saved candidate runs at 20 validation boundaries from two videos. The lowest-error length stayed the same at 16 boundaries. At the other four, keeping the original window's preferred length incurred an average of about 1 cm across all 20 boundaries, with one difference of 14 cm. That is a limitation worth reporting, but this pilot does not tell us that retraining would improve the deployed scheduler.

The 1 cm number is **hindsight regret**, not a measured change in scheduler accuracy. It compares the candidate that truly minimizes each scoring window's error, using ground truth. It is not a prediction made by our trained model.

## Scope and checks

- All 20 original validation boundaries: ten each from `ani1_new_f` and `ani16_new_`.
- Six saved next-chunk lengths: 32, 48, 64, 80, 96, 128; each followed by fixed 48-frame continuation.
- First 1,000 frames, 32 query points, eight-frame overlap.
- Original validation rows only; no held-out test trajectories were read for this pilot.
- No GPU rental, new Point4D inference, refitting, or memory-penalty selection.
- Every input archive's checksum and the run/ground-truth checksums were verified.
- All 120 original error labels were reproduced within 0.00000015 m. The fast rescorer also matched the repository scorer exactly on 18 checks: six candidates across three windows at one boundary.

## Windows compared

For the illustrative boundary whose completed prefix ends at frame 167:

| Window | Frames | Question |
|---|---|---|
| Original delayed window | 288–999 | How does this decision affect tracking after every candidate's first chunk has finished? |
| All new frames | 168–999 | How does it affect every new frame after the completed prefix? |
| After the shortest candidate | 192–999 | What if scoring starts after the 32-frame candidate, as first discussed? |

The same rules were applied relative to each of the 20 boundaries. Each extension adds identical frames and query identities for all six candidates. Different chunk boundaries do not prevent scoring the same video frames. Overlap remains eight frames.

The original window omits 120 new frames at every boundary. This is about 27.4% of the remaining frames on average across the sampled boundaries. The fraction grows at later boundaries, so the choice can matter more near the end of a clip.

## Main result

Each alternative uses the existing scoring rule: re-estimate one median GT/prediction norm scale per candidate on its scoring interval, then calculate mean 3D distance over valid point-frame annotations.

| Compared with the original window | All new frames | After shortest candidate |
|---|---:|---:|
| Lowest-error length changes | 4/20 (20%) | 5/20 (25%) |
| Lowest-error length unchanged | 16/20 | 15/20 |
| Median rank correlation across six lengths | 0.943 | 0.971 |
| Mean hindsight regret of original winner | 0.0100 m | 0.0096 m |
| Largest hindsight regret | 0.1418 m | 0.1428 m |

For example, the first regret column asks: on the all-new-frames window, how much worse is the original delayed-window winner than the best candidate for the all-new-frames window? The difference is zero when the same length wins. The mean includes all 20 boundaries.

The 0.0100 m average is about 0.59% of the mean hindsight-best error under the all-new-frames metric. This is descriptive and is not a claim of statistical significance or a predicted improvement from retraining.

### The four changed decisions

| Video | Boundary | All-new start | Delayed start | Original winner | All-new winner | Hindsight regret |
|---|---:|---:|---:|---:|---:|---:|
| ani16_new_ | 20 | 808 | 928 | 32 | 128 | 0.0127 m |
| ani16_new_ | 18 | 728 | 848 | 128 | 96 | 0.0066 m |
| ani1_new_f | 8 | 328 | 448 | 96 | 32 | 0.0387 m |
| ani1_new_f | 16 | 648 | 768 | 48 | 96 | 0.1418 m |

Each video has two changes among its ten boundaries. The mean regret is 0.0019 m for `ani16_new_` and 0.0181 m for `ani1_new_f`.

## Scale-alignment control

Changing a scoring window also changes the scale estimated by the original metric. To distinguish this from adding earlier frames, we repeated the extended-window scoring while holding each candidate's original delayed-window scale fixed.

| Extended window, with delayed-window scale held fixed | All new frames | After shortest candidate |
|---|---:|---:|
| Lowest-error length changes | 3/20 | 3/20 |
| Mean hindsight regret | 0.0037 m | 0.0029 m |

The changed boundaries are not necessarily the same in this control. At the largest primary difference (`ani1_new_f`, boundary 16), the winner does **not** change when scale is held fixed. Thus scale re-estimation contributes to the sensitivity; it would be misleading to attribute the full 14 cm difference simply to omitted early tracking errors. This control is diagnostic, not a proposed replacement evaluation metric.

## Memory versus runtime

Recorded costs from the same 20 validation examples:

| Length | Candidate peak memory (GiB) | Candidate time (s) | Time per new frame (ms) | Candidate + continuation time (s) |
|---|---:|---:|---:|---:|
| 32 | 11.55 | 1.80 | 74.9 | 40.31 |
| 48 | 14.59 | 2.88 | 72.0 | 40.02 |
| 64 | 17.62 | 4.21 | 75.2 | 40.56 |
| 80 | 20.66 | 5.67 | 78.8 | 40.85 |
| 96 | 23.70 | 7.40 | 84.1 | 41.40 |
| 128 | 29.77 | 11.24 | 93.7 | 42.84 |

New frames advanced by a candidate are its length minus eight. Candidate + continuation time sums its actual chunk runtimes through frame 999; the identical shared prefix is excluded. The measurements are single-pass historical observations, not repeated timing benchmarks.

- 32 had the lowest candidate peak memory at all 20 boundaries.
- 48 had the lowest candidate time per new frame at all 20 boundaries.
- 48 had the lowest total candidate-plus-continuation time at 16/20 boundaries, 32 at 3/20, and 64 at 1/20.
- Therefore the peak-memory penalty is a memory-cost heuristic, not an exact runtime objective. A runtime-based penalty should account for progress through the video, overlap, and continuation cost. Whole-video peak memory is best treated as a feasibility constraint if fitting the GPU is the requirement.
- At lambda = 0.05 m/GiB, the measured 32-to-64 memory penalty difference is approximately **0.304 m**, not 0.6 m.

As an additional **hindsight** diagnostic, minimizing true candidate error plus 0.05 times the saved memory charge gave the same winning lengths under all three scoring windows at all 20 boundaries. Those penalized winners were 32 at 15 boundaries and 48 at five. These are oracle calculations, not outputs of the learned tree. The penalty can mask some label differences; this does not establish that the trained policy is unaffected.

## Recommendation

Keep the existing frozen results and explain the delayed target as a choice to measure later effects. A blanket rerun is not justified by this pilot alone. The rankings are mostly stable and the average hindsight difference is small, but a 20% winner-change rate and one larger case mean the choice should not be called irrelevant.

If there is time for further method development, the next step is to rescore the training labels, refit the same scheduler architectures with the alternative target, and compare on validation using one fixed evaluation metric. Retraining is required to establish a policy-level effect. Any later use of already-viewed held-out clips for this comparison must be reported as exploratory.

For the stated goal of similar runtime, a runtime-aware chooser with a memory feasibility limit would be more directly aligned than a soft peak-memory charge. That would be a separate design change to test on training/validation, not something to substitute into the finished test results.

## Limits

These 20 boundaries come from only two videos and are correlated; they are not 20 independent videos. The pilot evaluates ground-truth candidate rankings, not learned-prediction quality, scheduler rollouts, model selection, or statistical significance. It does not establish the best scoring window or cost objective.

## Files and reproduction

The accompanying records are in [results/scoring-window-pilot-20261129](../results/scoring-window-pilot-20261129/), including the pre-run protocol, branch and boundary CSVs, machine-readable summary, and checksum receipts. The reproduction script is [scripts/scoring_window_pilot.py](../scripts/scoring_window_pilot.py). The original large prediction archives are not duplicated. Run `python3 scripts/scoring_window_pilot.py --help` for the three input/output paths needed with the existing local collection and evaluation repository.
