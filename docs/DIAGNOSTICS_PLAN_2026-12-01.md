# Diagnostics plan, December 1

Why the median tree wins on some test clips and fails badly on the dancer clips. These runs are diagnostics for the presentation and report. They do not choose, refit, or replace any policy. The tree and λ stay frozen.

## Why we are doing this

Our TF asked that a null or mixed result show two things:

1. The original hypothesis, and why we thought it would work.
2. The reason the experiments did or did not work, ideally with ablations.

## What the test says now

Source: `results/test-13-1000-2026-11-30/` and `results/test-13-1000-fixed64-2026-11-30/` on `11/30-test-results`. Official 13, first 1,000 frames, one A6000. `ani12_new_f` failed the projection check. `ani2` is about 192 m for every policy and stays out of the means.

| | Median tree | Fixed 48 | Fixed 64 |
| --- | ---: | ---: | ---: |
| Clip mean, no ani2 | 0.954 m | 0.940 m | 0.862 m |
| Scene mean, no ani2 | 1.055 m | 1.071 m | 0.981 m |
| Mean runtime | 128.7 s | 123.8 s | 141.0 s |
| Peak memory | 23.70 GiB | 14.59 GiB | 17.63 GiB |

- The tree beats fixed 48 on 6 of 11 clips (7 of 12 if `ani2` counts). Mean +1.4 cm, median −0.1 cm. A clip bootstrap 95% interval is about −7.7 to +12.8 cm.
- Fixed 64 beats fixed 48 on 7 of 11 clips. Mean −7.7 cm. Interval about −19.9 to +3.0 cm.
- The tree is cheaper than fixed 64 in runtime on every clip.
- The two big losses are dancers: `dancingroom1_3rd1` +46.0 cm and `dancingroom1_3rd` +22.7 cm against fixed 48.
- Fixed 64 is also worse than fixed 48 on 3 of 4 dancer clips. On the other 7 clips it is better on 6.
- Pass counts suggest the tree mostly stays at 48. Fixed 48 takes 25 passes on 1,000 frames. The tree takes 24 to 26. This is inferred, not logged.

## Questions

| Question | Experiment |
| --- | --- |
| Was there anything to win on test? Do dancers prefer shorter chunks? | G2, G3 |
| Is the tree better than random switching? | G4 |
| Does one switch move the error by tens of centimeters? | G5 |
| What did the tree actually choose, and were test features inside the training range? | G1 |
| Do our features predict when another length helps at all? | C3 |
| Is dancer failure about motion rather than occlusion? | C4 |

## CPU work

| ID | Task | Owner | Status |
| --- | --- | --- | --- |
| C1 | Check whether decisions are logged. `run_policy_session` already returns `outcome.decisions` with the features. `scripts/run_test_batch.py` does not write them. Save `decisions.json` and `passes.json` per run. | Gardenia | Finding done. Fix goes with C2. |
| C2 | Add two policies. Forced switch: fixed 48 except length L at boundary k. Seeded random over the six lengths. CPU tests on a fixture. | Gardenia | In progress |
| C3 | Leave-one-video-out on the 88 training rows. Tree vs always 48 vs hindsight. One change at a time: confidence features only, speed and overlap only, no history, min leaf 8, 16, 32, short menu vs full menu. Report regret against always 48. | Vivian to approve or run | Not started |
| C4 | Occlusion fraction, longest hidden run, and median point speed for the 32 scored queries, frames 0 to 999, for every test clip. Correlate with the 64 − 48 gain. | Gardenia | Local inputs exist for `dancingroom1_3rd2` and `seminar_g110_0315_ego1` only. The rest are computed on the GPU host from the same prepared `ground_truth.json` the runner scores. |

C3 numbers are one-step offline estimates, not full-video rollouts. Say so wherever they appear.

## GPU work

One session, two instances in parallel, about 3 hours, cap about $5.

Every new instance first runs fixed 48 on `dancingroom1_3rd1`. It must give 0.471 m. If it does not, stop and do not mix those results with the test table.

| ID | Run | Instance | Estimate | Depends on |
| --- | --- | --- | --- | --- |
| G1 | Median tree with decision logging, 11 clips | A6000 | 25 min | C1 |
| G2 | Fixed 32, 80, 96, 11 clips | A6000 | 1.5 h | none |
| G3 | Fixed 128 and fixed 48, 11 clips | A100 80 GB | 1 h | none |
| G4 | Random policy, seeds 0, 1, 2, 11 clips | A100, after G3 | 1.2 h | C2 |
| G5 | Fixed 48 with one forced switch to 32 or 96 at boundary 5, 10, 15, or 20. Clips: the three `dancingroom1` cameras, `seminar_g110_0315_ego1`, `ani14_new_`. | A6000, after G2 | 1 h | C2 |

Fixed 128 peaked at 53.5 GiB allocated in the five-scene sweep. An A6000 has 48 GB. Run 128 on an A100 80 GB. G3 runs fixed 48 on the same A100 so 128 has a same-hardware runtime ratio.

The G5 boundaries are fixed here, before any logs are read.

## Rules

- Same settings as the test: first 1,000 frames, 32 queries, overlap 8, 294 by 518, seed 0, `ani12_new_f` dropped, `ani2` out of the means.
- One job per GPU.
- Compare runtime only within one instance type. Error should not depend on the GPU. The check run confirms it.
- Back up every result folder, including decision logs, before deleting an instance.
- No refit, no new λ, no new policy selection from these runs. Report them as post-hoc analysis on test clips.

## How results will be read

| Result | Reading |
| --- | --- |
| G2 and G3: the best fixed length varies by clip and clearly beats fixed 64 | There was room to adapt. The predictor missed it. |
| G2 and G3: fixed 64 is near best everywhere | Little to win per video. The null is about the problem. |
| G2: 32 is best on dancers | Fast body motion favors shorter context. Opposite of the occlusion intuition. |
| G4: tree about equal to random | The learned part adds nothing measurable. |
| G5: one switch moves dancer error by tens of cm, others much less | Per-chunk switching is unstable on dancers. Explains +46 cm from about one switch. |
| G5: swings are small | The sensitivity story is wrong. Use G1 logs to find what happened. |
| C3: every variant is near always 48 | The features do not predict the gain. Root cause of the null. |
| C4: dancers differ in speed, not occlusion | Supports the motion explanation. |

## Slides this feeds

1. Hypothesis, in our words.
2. Test result, per clip, with fixed 64 error shown.
3. Why, part 1: C3 ablation table and G2/G3 headroom.
4. Why, part 2, dancers: C4 occlusion and speed, G5 sensitivity, G1 timeline.
