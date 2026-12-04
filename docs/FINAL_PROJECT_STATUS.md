# Final project status

CS2883. Gardenia Liu and Vivian Hui. Written December 2, 2026.

This is the fact record for the report. It states the frozen method and the three result sets that belong in the paper: the 20 saved moments, the five-clip validation, and the official test. It does not choose a headline claim. The December 4 report is still your writing.

Presentation: December 2, 2026, in class. Report: December 4, 2026, 11:59 p.m. America/New_York. The live paper source is the Overleaf project, not `report/main.tex`.

## Question

Point4D stays frozen. The tracker is not trained. The only learned piece is a small tree that chooses the next chunk length from the chunk that just finished.

The experiment asks whether that choice changes long-range 3D point-tracking error, runtime, and GPU memory relative to a video that always uses one length. The two fixed lengths in the final comparison are 48 and 64. Fixed 48 is the Point4D operating point. Fixed 64 is an official comparator, reported mainly so runtime and memory can be read against a longer fixed chunk.

## Method

### What runs

Each clip is cut into chunks. The allowed lengths are 32, 48, 64, 80, 96, and 128 frames. Overlap is 8 frames: after a chunk ending at frame `e`, the next chunk starts at `e - 7`. The tracker follows upstream Point4D stitching on that overlap. Adaptive overlap, a separate length for every point, and backward repair are out.

Images are resized to 294 by 518. Each clip tracks 32 query points. Those points are the initially visible, valid, in-bounds annotations with the largest motion. A clip is dropped before its error is read if the opening frame fails the 2 px projection check. It is not replaced.

Coordinates are the PointOdyssey world frame. The reported error uses one median scale for the whole scored clip, applied to every frame. Windows are not aligned separately. The scale is the median of `||ground truth|| / ||prediction||` over finite predictions with nonzero length.

The primary number is endpoint error (EPE): the mean 3D distance in meters over valid annotations. A missing prediction on a valid annotation stays in the denominator. The scorer can also compute threshold accuracy and survival. The tables below are EPE only.

### How a length is chosen

The first chunk of the learned policy is always 48. There is no finished chunk to read. Every later chunk is chosen from the chunk that just finished. Fixed 48 uses 48 on every chunk, including the first. Fixed 64 starts at 64 and stays at 64.

The inputs are five numbers from the finished chunk, and the same five numbers from the two chunks before it:

- confidence median
- confidence lower quantile (0.25)
- median speed, meters per frame
- confidence drop (median confidence on the first frame of the chunk minus the median on the last)
- overlap disagreement, meters (median, over up to eight shared frames, of the mean point distance)

A missing older chunk is an explicit empty slot, separate from a measured zero. A present history slot also carries its length, divided by 128. Ground truth is not an input.

A sixth measured quantity, the fraction of confidences below 0.5, is unused. On these rows the confidences sit near 2 to 199, so that fraction is 0.

The model is a depth-3 regression tree. A leaf needs 8 training rows. It predicts `error(length) - error(48)` for each of the six lengths. The target for 48 is 0. The splits were fit on the mean gap in each leaf. The deployed tree keeps those splits and replaces each leaf with the median gap of the training rows that landed there. In the low-confidence leaf the mean said 80 and the median said 32. The median version is the one that was validated and tested.

After the prediction, the score of a length is the predicted gap plus λ times that length’s training-mean seconds. λ is meters per second. It is applied after the prediction. It was not a training target. The deployed tree uses λ = 0, so it picks the length with the best predicted gap. The prediction for 48 is set back to 0 before that comparison. Past chunks supply features only. Their errors are not added up.

Memory is recorded and reported. It is not part of the score. An 80 GiB cap would only reject a length that cannot run. None of these jobs hit it.

Deployed files: `configs/validation-2026-11-30/median_tree/policy.json` and `scheduler.json`.

### How the training rows were made

Training is not a second pass through Point4D. At 88 saved boundaries the six lengths had already been run from the same incoming state, so each row stores six errors and the features of the chunk that had just finished. `r0_new_f_` is dropped. `ani1_new_f` and `ani16_new_` are not in the fit. Those two clips are the 20 moments below.

The labels are same-state measurements. The next chunk in a real video does follow the chosen length, and that is a different measurement. The 20 moments and the validation section below keep those two measurements apart.

## What each result is allowed to say

These are three measurements. Quote each one as itself.

| Result | What it is | What it decided |
| --- | --- | --- |
| 20 moments | On 20 frozen frames, look up the error of the length the tree would have picked. The next chunk does not follow that choice. | Nothing. It did not select the test policy. |
| Validation | Five clips, first 200 frames. The next chunk starts from the length that was actually chosen. | Which learned policy went to the test set. |
| Test | Official PointOdyssey 13, first 1,000 frames. Same tree, no refit. | The held-out number. It did not choose a new model. |

Point4D’s own long-video table uses 200 frames, chunk 48, overlap 8. Validation matches that length, about five chunks, with the first learned chunk forced to 48. The test uses 1,000 frames, about 25 chunks. Full videos were not used.

## The 20 moments

Ten boundaries on `ani1_new_f` and ten on `ani16_new_`. Both clips are animated and lightly occluded. At fixed 48 they do not look alike: `ani16_new_` averages 0.78 m and `ani1_new_f` averages 2.79 m. The training mean of 4.06 m is mostly one hard clip, `ani18_new_f`. The typical training row is 1.07 m. The typical row in this table is 1.49 m.

Error is the equal-moment mean, in meters. Hindsight reads the true error and picks the best measured length. It is a ceiling. The tree never sees that error.

| Policy | Mean error |
| --- | ---: |
| Hindsight, best of the six lengths | 1.690 m |
| Median-leaf tree, λ = 0 | 1.787 m |
| Always 48 | 1.787 m |
| Always 64 | 1.877 m |

The tree picks 32 on 12 moments and 48 on 8. The gains and the losses cancel, so it ties always 48. Hindsight is 9.7 cm lower than always 48, about 5.4%. That 9.7 cm exists only if the length changes from row to row. On these 20 rows the best length is 96 or 128 on 13 rows. Length 80 is never best.

Inside the short menu of 32, 48, and 64 only, the same ceiling is 3.6 cm (hindsight 1.751 m). The six-length ceiling on the 88 training rows is 15.0 cm (always 48 at 4.063 m, hindsight at 3.913 m).

## Validation

Five official PointOdyssey clips, chosen before looking at their error. One clip from each family, the alphabetically first clip in that family, skipping any clip whose occlusion fraction is above 0.9. `ani1_new_f` and `ani16_new_` stay out because the 20 moments already used them.

- `ani10_new_f`
- `cnb_dlab_0215_ego2`
- `egobody_3rd`
- `r1_new_`
- `scene_d78_3rd`

First 200 frames. 32 queries. Overlap 8. Images 294 by 518. All jobs shared one NVIDIA RTX A6000, and the tracker was loaded once, so the runtimes in this table can be compared with each other. They cannot be compared with the 1,000-frame table below.

The learned policy with the lowest equal-video error was sent to the official 13, whether or not it beat fixed 48. That policy was the median-leaf tree. Fixed 48 went with it as the baseline. Fixed 64 was run on the same five clips and is in the table.

Error is meters, lower better. The mean is the equal-video mean of the five clips. Runtime is the mean of the five video runtimes. Memory is the mean, across the five videos, of the runtime-weighted mean of each pass’s peak GPU allocation. Peak is the largest of those pass peaks.

| Policy | Mean error | Mean runtime | Mean memory | Peak memory |
| --- | ---: | ---: | ---: | ---: |
| Median tree, λ = 0 | 1.250 m | 27.2 s | 14.84 GiB | 23.70 GiB |
| Fixed 64, starts at 64 | 1.287 m | 26.0 s | 16.89 GiB | 17.63 GiB |
| Fixed 48 | 1.296 m | 25.0 s | 14.34 GiB | 14.59 GiB |

Per video, meters:

| Video | Median tree | Fixed 48 | Fixed 64 |
| --- | ---: | ---: | ---: |
| ani10_new_f | 2.987 | 3.188 | 3.083 |
| cnb_dlab_0215_ego2 | 0.152 | 0.149 | 0.193 |
| egobody_3rd | 0.504 | 0.501 | 0.532 |
| r1_new_ | 2.056 | 2.078 | 2.133 |
| scene_d78_3rd | 0.553 | 0.564 | 0.496 |

On this set the median tree is 4.6 cm below fixed 48 and 3.7 cm below fixed 64. Most of the gap versus fixed 48 is `ani10_new_f` (20.1 cm). On `cnb_dlab_0215_ego2` and `egobody_3rd` the tree is 0.3 cm above fixed 48. On `r1_new_` it is 2.2 cm below, and on `scene_d78_3rd` it is 1.2 cm below. Fixed 64 is the lowest error on `scene_d78_3rd`.

On these 200-frame clips the tree’s mean runtime is 27.2 s, against 25.0 s for fixed 48 and 26.0 s for fixed 64. Its mean memory sits between the two fixed policies. Its peak, 23.70 GiB, is a long chunk and is above both fixed peaks.

Raw rows: `results/validation-5-2026-11-30/summary.json`.

## Official test

Official PointOdyssey test list, first 1,000 frames, 32 queries, overlap 8, images 294 by 518, one RTX A6000. The tracker was loaded once. The tree is the same median-leaf history tree at λ = 0. It was not refit after validation. Fixed 64 uses the same protocol and starts at 64.

The 13 clips are `ani12_new_f`, `ani14_new_`, `ani2`, `anima5_s`, `cab_e_3rd`, `dancingroom1_3rd`, `dancingroom1_3rd1`, `dancingroom1_3rd2`, `dancingroom3_3rd`, `egobody_egocentric`, `seminar_g110_0315_3rd`, `seminar_g110_0315_ego1`, `seminar_g110_0315_ego2`. The five validation clips were not rerun.

`ani12_new_f` was dropped before its error was read. The opening frame failed the 2 px projection check. Twelve clips were scored.

`ani2` is about 192 m for all three policies. It is left out of every accuracy mean below and kept as its own row. Its runtime and memory look like the other clips, so the cost averages use all 12 scored clips. Dropping it moves those runtime averages by less than 0.6 s.

Two accuracy summaries are both real. They answer different questions, and they disagree about the tree versus fixed 48. Quote the scene mean first, then the equal-video mean, and say which clips each one averages.

**Scene mean.** One number per scene. `dancingroom1_3rd`, `dancingroom1_3rd1`, and `dancingroom1_3rd2` are one scene. The three `seminar_g110_0315` clips are one scene. `dancingroom3_3rd` is its own scene. `ani2` is excluded. Seven scenes.

| Scene | Median tree | Fixed 48 | Fixed 64 |
| --- | ---: | ---: | ---: |
| cab_e_3rd | 0.267 | 0.258 | 0.229 |
| seminar_g110_0315 | 0.620 | 0.692 | 0.506 |
| dancingroom1 | 0.934 | 0.729 | 0.802 |
| egobody_egocentric | 0.873 | 0.874 | 0.845 |
| dancingroom3 | 1.116 | 1.114 | 1.160 |
| ani14_new_ | 1.349 | 1.542 | 1.018 |
| anima5_s | 2.225 | 2.287 | 2.307 |
| Scene mean, ani2 excluded | 1.055 | 1.071 | 0.981 |
| ani2, excluded from the mean | 191.907 | 192.857 | 191.890 |

**Equal-video mean.** One number per scored clip, `ani2` excluded. Eleven clips.

| | Median tree | Fixed 48 | Fixed 64 |
| --- | ---: | ---: | ---: |
| Equal-video mean, ani2 excluded | 0.954 | 0.940 | 0.862 |

On the scene mean the tree is 1.6 cm below fixed 48 and 7.4 cm above fixed 64. On the equal-video mean the tree is 1.4 cm above fixed 48 and 9.2 cm above fixed 64. Fixed 64 is the lowest of the three on both summaries.

Per clip, ranked by fixed 48 error. Meters. `ani2` is last and stays out of both means.

| Clip | Median tree | Fixed 48 | Fixed 64 |
| --- | ---: | ---: | ---: |
| cab_e_3rd | 0.267 | 0.258 | 0.229 |
| seminar_g110_0315_ego2 | 0.318 | 0.421 | 0.210 |
| dancingroom1_3rd1 | 0.931 | 0.471 | 0.565 |
| dancingroom1_3rd | 0.784 | 0.557 | 0.764 |
| seminar_g110_0315_3rd | 0.678 | 0.648 | 0.613 |
| egobody_egocentric | 0.873 | 0.874 | 0.845 |
| seminar_g110_0315_ego1 | 0.865 | 1.006 | 0.696 |
| dancingroom3_3rd | 1.116 | 1.114 | 1.160 |
| dancingroom1_3rd2 | 1.088 | 1.159 | 1.076 |
| ani14_new_ | 1.349 | 1.542 | 1.018 |
| anima5_s | 2.225 | 2.287 | 2.307 |
| ani2, out of the mean | 191.907 | 192.857 | 191.890 |

### Runtime and memory on the test

This is the comparison fixed 64 is in the paper to support. Same 12 scored clips, same A6000, tracker loaded once. Lower runtime is faster. Memory is GPU allocation, not a term in the scheduler’s score.

| | Median tree | Fixed 48 | Fixed 64 |
| --- | ---: | ---: | ---: |
| Mean runtime | 128.7 s | 123.8 s | 141.0 s |
| Mean memory | 15.61 GiB | 14.54 GiB | 17.51 GiB |
| Peak memory | 23.70 GiB | 14.59 GiB | 17.63 GiB |

Against fixed 64, the tree’s mean runtime is 12.3 s lower (141.0 s to 128.7 s) and its mean memory is 1.9 GiB lower (17.51 GiB to 15.61 GiB). Against fixed 48, the tree’s mean runtime is 4.9 s higher and its mean memory is 1.1 GiB higher. The tree’s peak, 23.70 GiB, is a 96-frame chunk and is above both fixed peaks. Fixed 48 peaks at 14.6 GiB. Fixed 64 peaks at 17.6 GiB. Clips whose tree peak stays at 14.59 GiB ran only short chunks. Clips whose peak is 23.70 GiB took at least one long chunk.

The 200-frame validation does not show the same runtime gap. There the tree is slightly slower than both fixed policies. Use the 1,000-frame table when comparing cost on the official test, and keep the validation cost table in the validation section.

Raw rows: `results/test-13-1000-2026-11-30/summary.json` and `results/test-13-1000-fixed64-2026-11-30/summary.json`. The stored `mean_error_m` in those files averages all 12 scored clips, including `ani2`, and lands near 17 m. That is the outlier, not the summary to cite. The means in the tables above match the per-clip rows with `ani2` removed.

## Limitations to keep in the report

- The tracker is frozen. The only action is the next shared chunk length.
- Scored clips are prefixes: 200 frames for validation, 1,000 frames for the test. Full PointOdyssey videos were not the evaluation.
- Thirty-two motion-ranked points are not the full annotation set.
- One median scale is fit per scored clip. It is one scale for the whole prefix, and it is still a scale fit to that clip’s ground truth.
- The 20 moments are frozen frames. A lookup there is not a video whose later chunks follow the choice.
- On those moments the six-length ceiling is 9.7 cm under always 48. The deployed tree ties always 48 and does not collect that gap.
- The validation gap versus fixed 48 is 4.6 cm on five clips, and most of it is one clip, `ani10_new_f`.
- The scene mean and the equal-video mean disagree on the tree versus fixed 48. Both are in the test section so a reader can see the disagreement.
- `ani12_new_f` never entered the mean. `ani2` is about 192 m on every policy and is reported separately.
- Labels were collected from saved same-state branches. The test rollout then feeds the tree its own previous chunks.
- The tree’s score ignores runtime. λ is 0. A long chunk is chosen whenever the predicted gap says so, which is why peak memory can reach 23.7 GiB while mean runtime stays under fixed 64.
- Runtimes are comparable inside one table, on one shared A6000 with the tracker loaded once. Validation seconds and test seconds are different videos.
- Five validation clips and seven test scenes are a small sample. No uncertainty interval is in these tables.
- Confidence values from Point4D on these rows are large scores, not probabilities in `[0, 1]`.

## Left out on purpose

These runs exist and are not part of this record. The report can say they were exploratory and stop there.

- Short-menu tree, engineered-feature tree, linear models, and the λ grid. The five-clip table originally ranked three learned policies. The median-leaf tree was the one sent forward. The other two lost to fixed 48 on that table (short tree 1.323 m, engineered tree 1.361 m) and are not test results.
- The November 30 held-out pair and the five occlusion clips. Those videos scored an older tree fit to absolute error. They are not a score for the median-leaf tree.
- Synthetic clips, the sped-up synthetic set, and the mixed-time clip.
- `report/main.tex`. The live source is Overleaf.

## Where a draft can pick up each section

| Report section | Use |
| --- | --- |
| Problem | Frozen Point4D, chunk length as the only action, fixed 48 as the operating point, fixed 64 as the longer fixed chunk for cost. |
| Method | The protocol, the five features, the depth-3 median-leaf tree, λ = 0, first chunk fixed at 48. |
| Setup | Splits, 32 queries, 294×518, overlap 8, one median scale, EPE. The three-way table of what each result means. |
| Diagnostic | The 20-moment table and the 9.7 cm hindsight line. |
| Model selection | The five-clip validation table, including that the gap is concentrated on `ani10_new_f`. |
| Main result | Scene mean first, equal-video mean second, then the per-clip test table. |
| Cost | The 1,000-frame runtime and memory table. Fixed 64 is the long fixed chunk in that comparison. State the peak separately from the mean. |
| Limitations | The list above. |

## File index

| Item | Path |
| --- | --- |
| This record | `docs/FINAL_PROJECT_STATUS.md` |
| Method and validation write-up | `docs/experiment-log/GAME_PLAN_2026-11-30.md` |
| Test handoff the tables follow | `docs/experiment-log/TEST_HANDOFF_2026-11-30.md` |
| Deployed tree | `configs/validation-2026-11-30/median_tree/` |
| Validation rows | `results/validation-5-2026-11-30/summary.json` |
| Test, tree and fixed 48 | `results/test-13-1000-2026-11-30/summary.json` |
| Test, fixed 64 | `results/test-13-1000-fixed64-2026-11-30/summary.json` |
| Report source and PDF | `report/main.tex`, `report/final_report.pdf` |
