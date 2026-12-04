# Full-menu fit, November 30, 2026

One CPU fit. It was not used to pick a deployed policy. The score is the 20 saved moments on `ani1_new_f` and `ani16_new_`. This is not a full-video run.

## Setup

- Menu: 32, 48, 64, 80, 96, 128.
- Target: error of that length minus error of 48. The 48 column is set back to 0 when a length is chosen.
- Models: linear, and one depth-3 history tree. A leaf must hold 8 training rows.
- Choice, after the prediction: plain lowest score, and the 5 cm gate that stays at 48 unless a length is predicted at least 5 cm better. λ is 0 or 0.05, in meters per second of the training-mean branch time. λ is not in the fit.
- Features: the five live summaries. The fraction below 0.5 is left out. A second fit adds relative confidence spread, overlap divided by motion, and the change in confidence, overlap, and speed versus the previous chunk.

## Hindsight ceiling

These match the menu check. Hindsight reads the true error.

| Set | Always 48 | Best length | Saved |
| --- | ---: | ---: | ---: |
| 88 training moments | 4.063 m | 3.913 m | 15.0 cm |
| 20 validation moments | 1.787 m | 1.690 m | 9.8 cm |

On the 20 moments the best length is 96 on 9 rows, 128 on 4, 32 on 4, 64 on 2, and 48 on 1. Length 80 is never the best. Always 96 is 1.792 m, 0.4 cm worse than always 48. The 9.8 cm exists only if the length changes from row to row.

## What the fits scored

| Fit | Rule | Mean error | Versus always 48 |
| --- | --- | ---: | ---: |
| Five-feature tree, either λ, either rule | stays the same | 1.840 m | 5.2 cm worse |
| Engineered tree, λ = 0, plain | 80×9, 96×6, 32×5 | 1.835 m | 4.7 cm worse |
| Engineered tree, λ = 0.05 or the 5 cm gate | 80×9, 48×5, 32×5, 96×1 | 1.837 m | 4.9 cm worse |
| Either linear model | switches on almost every row | 1.845 to 1.873 m | 6 to 9 cm worse |

The engineered tree's large leaf covers 63 training rows and prefers 96 by 1.0 cm. The leaf that fires on 9 validation rows prefers 80 by 56 cm in training, because the newer history chunk's confidence is below 13.5. That switch is the miss: 80 is the length the validation moments never want.

Leaving one training video out at a time, the same tree saves about 1 cm with λ = 0 and about 6 cm with λ = 0.05, pooled over the other training videos. That did not carry to `ani1_new_f` and `ani16_new_`.

Numbers and the tree text: `results/cpu-refit-full-menu-2026-11-30/summary.json`.
