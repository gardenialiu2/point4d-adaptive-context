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
| C1 | Save decisions. `scripts/run_test_batch.py` and `scripts/run_diagnostics.py` now write `decisions.json` and `passes.json` per run. For the tree, each decision record has `scheduler_inputs`: the five summaries of the finished chunk it read, and the two chunks before it. | Gardenia | Done |
| C2 | Policies in `runner.py`: `diag_fixed` (any of the six lengths), `diag_random` (first chunk 48, then uniform, seeded per decision), `diag_forced_switch` (48 except one decision). They read no confidence and no ground truth. Tests in `tests/test_diagnostics.py`. | Gardenia | Done. Full suite 304 passed on CPU. |
| C3 | `scripts/ablate_scheduler_lovo.py`. Leave-one-training-video-out. Controls: always 48, best fixed length on the other videos, hindsight. Variants: deployed, mean leaf, confidence only, motion only, no history, min leaf 16 and 32, short menu, 5 cm gate, linear. Reports saved vs 48, regret vs hindsight, videos better than 48, and a video bootstrap interval. | Vivian to approve or run | Script done and tested on synthetic rows. Needs `results/v1v2-2026-11-29/new_target_rows.json`, which is not on GitHub yet. |
| C4 | `scripts/clip_difficulty.py`. Hidden fraction, hidden-run lengths, share of runs within 40 and beyond 120 frames, and median point speed for the scored queries, joined with any results summaries. | Gardenia | Script done. Run on the GPU host after the clips are prepared. Local preview below. |

C4 local preview, from inputs prepared on November 24 for two clips. Those queries may not be the exact 32 scored on November 30. The GPU host recomputes all clips from the real scored inputs.

| Clip | Hidden | Longest hidden run | Runs within 40 | Median speed | 64 − 48 | Tree − 48 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dancingroom1_3rd2 | 0.63 | 147 | 0.96 | 0.055 m/frame | −8.3 cm | −7.1 cm |
| seminar_g110_0315_ego1 | 0.56 | 140 | 0.92 | 0.015 m/frame | −31.0 cm | −14.1 cm |

Occlusion is similar. The dancer's points move about 3.6 times faster.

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

## How to run

On each new instance, from this branch:

```sh
bash scripts/remote_diagnostics_setup.sh
```

It installs the same packages, checkpoint revision, and test archive as the November 30 test, extracts the 13 clips, and runs the check. It ends with `CHECK_DONE` and a `check` event. If the check fails, the script exits nonzero. Stop there.

Then, one group at a time, one process per GPU:

```sh
# A6000
.venv/bin/python -u scripts/run_diagnostics.py G1
.venv/bin/python -u scripts/run_diagnostics.py G2
.venv/bin/python -u scripts/run_diagnostics.py G5

# A100 80 GB
.venv/bin/python -u scripts/run_diagnostics.py G3
.venv/bin/python -u scripts/run_diagnostics.py G4
```

Split a group across GPUs with `--only` or `--clips`, for example `G2 --only fixed_32 fixed_80`. A finished run is skipped on restart. `--dry-run` prints the plan without loading the model.

Outputs go to `results/diagnostics-2026-12-01/<group>/<clip>/<policy>/` with `metrics.json`, `decisions.json`, and `passes.json`, and `<group>/summary.json` per group. Prepared clips are shared in `results/diagnostics-2026-12-01/prepared/`.

C4 on the host, after any group has prepared the clips:

```sh
.venv/bin/python scripts/clip_difficulty.py \
  --prepared results/diagnostics-2026-12-01/prepared \
  --results results/test-13-1000-2026-11-30/summary.json \
            results/test-13-1000-fixed64-2026-11-30/summary.json \
            results/diagnostics-2026-12-01/G2/summary.json \
            results/diagnostics-2026-12-01/G3/summary.json \
  --out results/diagnostics-2026-12-01/clip_difficulty.json
```

C3 on any CPU, once the rows file exists:

```sh
python scripts/ablate_scheduler_lovo.py \
  --rows results/v1v2-2026-11-29/new_target_rows.json \
  --out results/diagnostics-2026-12-01/c3_lovo_ablation.json
```

Copy `results/diagnostics-2026-12-01/` off the host and check it before deleting the instance.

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
