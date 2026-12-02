# Five-clip validation, 2026-11-30

One A6000. First 200 frames. 32 queries. Overlap 8. The tracker was loaded once. The GPU is deleted.

Clips: `ani10_new_f`, `cnb_dlab_0215_ego2`, `egobody_3rd`, `r1_new_`, `scene_d78_3rd`.

Error is meters. The mean is the equal-video mean. Memory is the mean, across videos, of the runtime-weighted mean of each pass's peak GPU allocation. Peak is the largest of those pass peaks.

| Policy | Mean error | Mean runtime | Mean memory | Peak memory |
| --- | ---: | ---: | ---: | ---: |
| Median tree, λ = 0 | 1.250 m | 27.2 s | 14.84 GiB | 23.70 GiB |
| Fixed 64, starts at 64 | 1.287 m | 26.0 s | 16.89 GiB | 17.63 GiB |
| Fixed 48 | 1.296 m | 25.0 s | 14.34 GiB | 14.59 GiB |
| Short tree, λ = 0.05 | 1.323 m | 25.2 s | 14.07 GiB | 14.59 GiB |
| Engineered tree, λ = 0 | 1.361 m | 27.5 s | 19.86 GiB | 22.18 GiB |

| Video | Median | Short | Engineered | Fixed 48 | Fixed 64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ani10_new_f | 2.987 | 3.322 | 3.379 | 3.188 | 3.083 |
| cnb_dlab_0215_ego2 | 0.152 | 0.149 | 0.159 | 0.149 | 0.193 |
| egobody_3rd | 0.504 | 0.501 | 0.544 | 0.501 | 0.532 |
| r1_new_ | 2.056 | 2.078 | 2.178 | 2.078 | 2.133 |
| scene_d78_3rd | 0.553 | 0.564 | 0.543 | 0.564 | 0.496 |

The median tree is the learned policy to send to the official 13, with fixed 48 as the baseline. That test has not been run. Full rows are in `summary.json`. The same note is in `docs/experiment-log/GAME_PLAN_2026-11-30.md`.
