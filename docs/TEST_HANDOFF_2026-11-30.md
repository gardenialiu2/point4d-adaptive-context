# Handoff for Gardenia, test results, November 30

Fixed 48 and the median-leaf tree are finished on the official PointOdyssey test set. Fixed 64 is still running. Do not write the test conclusion until that table is back. Do not start a second machine for fixed 64.

## What finished

Official 13, first 1,000 frames, 32 queries, overlap 8, images 294 by 518, one A6000. Policies: median-leaf tree at λ = 0, and fixed 48. The tracker was loaded once.

`ani12_new_f` was dropped before its error was read. The opening frame failed the 2 px projection check. Twelve clips were scored. Raw rows: `results/test-13-1000-2026-11-30/summary.json`.

`ani2` is about 192 m for both policies. That clip sets the equal-video mean, which is 16.867 m for the tree and 16.933 m for fixed 48. Report `ani2` in the per-clip table. Leave it out of the summary mean.

Without `ani2`, the equal-video mean is 0.954 m for the tree and 0.940 m for fixed 48. Fixed 48 is 1.4 cm ahead. The three dancingroom1 cameras count three times in that mean.

One number per scene, still without `ani2`: the tree is 1.055 m and fixed 48 is 1.071 m. The tree is 1.6 cm ahead. Dancingroom1 is the scene the tree loses. Seminar is the scene it wins.

| Scene | Median tree | Fixed 48 |
| --- | ---: | ---: |
| ani14_new_ | 1.349 | 1.542 |
| ani2, report separately | 191.907 | 192.857 |
| anima5_s | 2.225 | 2.287 |
| cab_e_3rd | 0.267 | 0.258 |
| dancingroom1, three cameras | 0.934 | 0.729 |
| dancingroom3 | 1.116 | 1.114 |
| egobody_egocentric | 0.873 | 0.874 |
| seminar_g110_0315, three cameras | 0.620 | 0.692 |

Mean runtime is 128.7 s for the tree and 123.8 s for fixed 48. Mean memory is 15.61 GiB and 14.54 GiB. Peak memory is 23.70 GiB and 14.59 GiB. The 23.7 GiB peak is a 96-frame chunk. A fixed-48 video peaks at 14.6 GiB and takes 25 passes.

## What is still running

Fixed 64, same 13 clips, same first 1,000 frames, same A6000 class, about $0.36 an hour. It starts at 64. It is not in this commit.

## How to read the earlier notes

`docs/GAME_PLAN_2026-11-30.md` is the method. The 20 moments and the five-clip validation are not this test. The November 30 held-out videos scored an older tree. They are not a score for the median leaf.
