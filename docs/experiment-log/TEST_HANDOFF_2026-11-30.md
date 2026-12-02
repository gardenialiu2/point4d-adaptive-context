# Handoff for Gardenia, test results, November 30

Fixed 48, fixed 64, and the median-leaf tree are finished on the official PointOdyssey test set. The GPU is deleted.

## What finished

Official 13, first 1,000 frames, 32 queries, overlap 8, images 294 by 518, one A6000. The tracker was loaded once. The tree is the median-leaf history tree at λ = 0. Fixed 64 starts at 64 and stays at 64.

`ani12_new_f` was dropped before its error was read. The opening frame failed the 2 px projection check. Twelve clips were scored.

`ani2` is about 192 m for all three. Leave it out of the summary mean. It is the last row below.

Rows are ranked by fixed 48 error, lowest first. Error is meters.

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
| ani2, leave out of the mean | 191.907 | 192.857 | 191.890 |
| Equal-video mean, no ani2 | 0.954 | 0.940 | 0.862 |

One number per scene, same ranking, still without `ani2` in the mean. Dancingroom1 and seminar each average their three cameras.

| Scene | Median tree | Fixed 48 | Fixed 64 |
| --- | ---: | ---: | ---: |
| cab_e_3rd | 0.267 | 0.258 | 0.229 |
| seminar_g110_0315 | 0.620 | 0.692 | 0.506 |
| dancingroom1 | 0.934 | 0.729 | 0.802 |
| egobody_egocentric | 0.873 | 0.874 | 0.845 |
| dancingroom3 | 1.116 | 1.114 | 1.160 |
| ani14_new_ | 1.349 | 1.542 | 1.018 |
| anima5_s | 2.225 | 2.287 | 2.307 |
| ani2, leave out of the mean | 191.907 | 192.857 | 191.890 |
| Scene mean, no ani2 | 1.055 | 1.071 | 0.981 |

Fixed 64 is ahead on the scene mean by 9.0 cm versus fixed 48 and by 7.4 cm versus the tree. Fixed 48 still wins dancingroom1. The tree wins anima5 only.

## Runtime and memory

Average over the 12 scored clips. `ani2` does not change these, because its runtime and memory match the other clips.

| | Median tree | Fixed 48 | Fixed 64 |
| --- | ---: | ---: | ---: |
| Mean runtime | 128.7 s | 123.8 s | 141.0 s |
| Mean memory | 15.61 GiB | 14.54 GiB | 17.51 GiB |
| Peak memory | 23.70 GiB | 14.59 GiB | 17.63 GiB |

The tree peak is a 96-frame chunk. Fixed 48 peaks at 14.6 GiB. Fixed 64 peaks at 17.6 GiB.

Raw rows: `results/test-13-1000-2026-11-30/summary.json` and `results/test-13-1000-fixed64-2026-11-30/summary.json`.

## How to read the earlier notes

`docs/experiment-log/GAME_PLAN_2026-11-30.md` is the method. The 20 moments and the five-clip validation are not this test. The November 30 held-out videos scored an older tree. They are not a score for the median leaf.
