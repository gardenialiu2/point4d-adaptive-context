# Final learned scheduler, November 30, 2026

This is the model to stop on. It does not beat fixed 48.

## Model

- Menu: 32, 48, 64, 80, 96, 128.
- Fit on the 88 training moments. Target is the error gap versus 48.
- Depth-3 tree on the five live features. A leaf needs 8 training rows.
- The length comes from the median gap in the leaf, not the average. In the leaf of 8 rows with low previous confidence, the average said 80 and the typical row said 32.
- λ and the 5 cm gate do not change the choice. The predicted gaps in the switching leaves are about 28 cm, which is larger than either penalty.

## Result on the 20 saved moments

Videos: `ani1_new_f` and `ani16_new_`.

| Policy | Mean error |
| --- | ---: |
| Always 48 | 1.787 m |
| This tree | 1.787 m |
| Hindsight best length | 1.690 m |

The tree picks 32 on 12 moments and 48 on 8. The helpful 32s and the harmful 32s cancel. The average-leaf version of the same tree, which picks 80, scores 1.840 m.

Hindsight still has 9.8 cm available. This scheduler does not get it.

The full-video runs already collected on November 30 are a different, older tree. They are not a score for this model.
