# Hindsight ceiling on the 20 saved validation moments

Written November 30, 2026. This is a ceiling, not a scheduler. The chooser reads the true error and then picks the best length. The deployed scheduler never sees that number.

## What was measured

- Source: `results/v1v2-2026-11-29/new_target_rows.json`.
- Drop `r0_new_f_`. Keep `split == val`. That is 20 moments on `ani1_new_f` and `ani16_new_`.
- Each moment already stores the error of lengths 32, 48, and 64 from the same starting frame.
- Fixed 48 uses `error_48` on every moment.
- The ceiling uses the smaller of `error_32`, `error_48`, and `error_64` on every moment.

| Rule | Mean error |
| --- | ---: |
| Always 48 | 1.787 m |
| Hindsight best of 32, 48, 64 | 1.751 m |
| Difference | 0.036 m |

The best length is 48 on 8 moments, 32 on 7, and 64 on 5. The median gain over 48 is 0.012 m. Five moments beat 48 by more than 0.05 m. Two beat it by more than 0.10 m. The largest single gain is 0.164 m (`ani16_new_` boundary 18, length 32).

## Per moment

Error is meters. Gain is how much the best length beats 48. A gain of 0 means 48 was already best.

| Video | Boundary | 32 | 48 | 64 | Best | Gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ani16_new_ | 12 | 1.007 | 0.780 | 0.856 | 48 | 0.000 |
| ani16_new_ | 20 | 0.917 | 0.926 | 0.917 | 64 | 0.009 |
| ani1_new_f | 4 | 2.094 | 2.109 | 2.251 | 32 | 0.015 |
| ani16_new_ | 4 | 0.773 | 0.720 | 0.785 | 48 | 0.000 |
| ani1_new_f | 2 | 1.978 | 2.058 | 2.223 | 32 | 0.080 |
| ani16_new_ | 18 | 0.663 | 0.827 | 0.755 | 32 | 0.164 |
| ani1_new_f | 20 | 3.991 | 4.035 | 4.025 | 32 | 0.044 |
| ani1_new_f | 14 | 2.927 | 3.017 | 3.245 | 32 | 0.090 |
| ani1_new_f | 6 | 2.128 | 2.225 | 2.489 | 32 | 0.097 |
| ani1_new_f | 8 | 2.232 | 2.347 | 2.573 | 32 | 0.115 |
| ani16_new_ | 14 | 1.050 | 0.818 | 0.801 | 64 | 0.017 |
| ani16_new_ | 6 | 0.777 | 0.712 | 0.782 | 48 | 0.000 |
| ani16_new_ | 10 | 0.953 | 0.751 | 0.763 | 48 | 0.000 |
| ani1_new_f | 12 | 2.922 | 2.719 | 2.912 | 48 | 0.000 |
| ani1_new_f | 10 | 2.573 | 2.514 | 2.640 | 48 | 0.000 |
| ani16_new_ | 16 | 0.908 | 0.838 | 0.792 | 64 | 0.046 |
| ani16_new_ | 8 | 0.897 | 0.727 | 0.720 | 64 | 0.007 |
| ani1_new_f | 16 | 3.323 | 3.292 | 3.503 | 48 | 0.000 |
| ani1_new_f | 18 | 3.682 | 3.601 | 3.817 | 48 | 0.000 |
| ani16_new_ | 2 | 0.804 | 0.729 | 0.695 | 64 | 0.034 |

## What this number is not

- It is not a trained model. Any real scheduler has to choose before it sees these errors.
- It is one frozen moment, not a full video. The next chunk does not follow the chosen length.
- It is the most a 32/48/64 rule could save on this table: 3.6 cm.

The same ceiling on the 88 training moments is larger: always 48 is 4.063 m, hindsight is 3.951 m, a save of 0.112 m. That training gap did not show up at this size on the 20 validation moments.

## Scheduler decision from this table

The policy to move forward with is fixed 48.

- The depth-3 tree and the linear model, fit on the gap against 48, both scored worse than 1.787 m on these 20 moments.
- The obvious hand rule is: if confidence is low, pick 32. The training-best cutoff is confidence below 106.5. That rule improves the 88 training moments from 4.063 m to 3.996 m. On the 20 validation moments it scores 1.806 m, which is worse than always 48.
- No cutoff on that confidence rule beat always 48 on the validation moments.
