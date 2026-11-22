# Cost-aware scheduler split

Updated November 20, 2026. This replaces accuracy-only training in [SCHEDULER_EXPERIMENT.md](SCHEDULER_EXPERIMENT.md). Point4D stays frozen. The overlap stays at eight frames. The only lengths are 32, 48, and 64.

## Decision

Do not train a scheduler to predict the most accurate length. On both development clips, and on all six same-state triples, 64 has the lowest 3D error. A model fit to that label would always output 64.

The next objective is cost-aware. The hindsight label is the length with the best accuracy after a penalty on peak memory. Tracking time is not the main cost: it stays between 25.2 and 26.8 seconds, while memory is 17.5 GiB at 32 frames, 23.5 GiB at 48, and 29.5 GiB at 64. FLOPs were not measured.

The two clips show why a penalty could change the label. From 48 to 64, the robot error falls by 0.516 m and the person error falls by 0.004 m, for the same memory increase. A penalty that refuses a 0.004 m gain and still accepts a 0.516 m gain would pick different lengths. Do not choose that penalty from these two clips. Choose it on validation scenes, freeze it, and only then look at test scenes. The robot clip and the person clip stay development data.

## What each person does

Gardenia runs Point4D. Vivian owns the decision rule, the labels, and the paper. Neither starts a new GPU session until the validation scene list and the penalty rule are written down.

| Order | Gardenia | Vivian | Waits on |
| --- | --- | --- | --- |
| 1 | Nothing new on the GPU | Write the penalty rule: score equals 3D error plus a weight times peak memory. The weight is a validation choice, not a number fit on the two development clips | The measured batch, which is done |
| 2 | Propose held-out scene families that do not include these two clips. Freeze the point and frame selection before any run | Review that list and mark train, validation, and test by scene family | Step 1 |
| 3 | Run fixed 32, 48, and 64 from the same saved states on the training and validation scenes. Record runtime and peak memory for every pass | Score the three branches on the same frames. Apply the frozen rule and record the hindsight length. Stop if every validation boundary still prefers one length | Step 2 |
| 4 | Run the saved policy on the test scenes. Also run fixed 32, fixed 48, fixed 64, and a random choice among the three, through the same runner | Train only if step 3 shows more than one hindsight length. The model sees confidence features only, and it may output only 32, 48, or 64. Fit preprocessing on train. The test scenes stay untouched until the model is frozen | Step 3 |
| 5 | Return the test rollouts, the window list, and the full cost ledger, including any discarded pass | Plot accuracy against peak memory. Mark the hindsight choice as a diagnostic | Step 4 |

Ground truth is used to build labels and to score held-out video. It is never a model input.

## Still out

An accuracy-only model trained on the current six triples, a length other than 32, 48, or 64, a change of overlap, a separate schedule for every point, backward repair, and any update of Point4D's weights.
