# 11/23 5:30pm — two-agent plan

> Current redesign override: Gardenia has removed automatic runtime-budget selection and deferred mixed-history collection. Numeric runtime eligibility rules below are historical. See [the active redesign plan](SCHEDULER_REDESIGN_PLAN.md). Keep measurement/provenance checks; Gardenia/Vivian own validation tradeoff and lambda decisions.

The project is done when a frozen scheduler chooses the next Point4D chunk during inference, and that policy has been run on test videos it never trained on.

**Agent instruction.** You are either Gardenia or Vivian. Before any tool call, rental, edit, or shell command, send the human the TLDR for your person, in the words written below. At the start of every step, send that step's "Tell the human" line, wait until it is in the chat, then do the work. Say what step you are on in ordinary language. Do not open with file names.

Point4D stays frozen. Overlap stays eight. The legal lengths are 32, 48, 64, 80, 96, and 128. The first chunk of every video is fixed at 48. After that, the scheduler reads the chunk that just finished, predicts the 3D error of each length, and picks the length with the smallest predicted error plus λ times measured runtime. Ground truth is for labels and for scoring. It is never a model input. Memory is reported next to every run and is not added into the score. The winner is the validation setting with the lowest 3D error whose runtime is at most 1.0× fixed 48. The 1.25× and 1.5× budgets stay declared. Fixed 48 is always allowed. The students write the report. Agents stop at the results packet.

Gardenia runs the GPUs. Vivian owns the scheduler. The two pilot clips, `r4_new_f` and `scene_d78_0318_3rd`, stay out of train, validation, and test.

---

## Gardenia

### TLDR

You run the computers. Vivian decides what the model learns and which setting wins. You collect the training labels, and later you run her frozen scheduler on the test videos. You do not train the model, pick λ, or peek at a test score to change a setting. There are two paid sessions. In the first, you branch every train and validation video into the six chunk sizes and hand her a label file. In the second, you run the comparisons she names, back up, and turn the GPU off.

How many videos is your call. The working assumption is 15. You can change that count, the clip length, and how many boundaries each clip gets, before the first paid session. Vivian’s trainer does not care about the count. It reads one row per boundary.

### Tell the human, then work

1. **Tell the human:** "I'm setting up the six-way collector on the CPU. No GPU yet. One saved frame will branch into 32, 48, 64, 80, 96, and 128, and every branch will finish the clip at 48."
   Start from `origin/part-a/scheduler-label-collector`. Add 80, 96, and 128 to that collector. Do not write a second one. One saved incoming state feeds all six lengths. Continuation stays fixed 48. The planner refuses the two pilot families, overlapping families, test jobs, duplicate boundaries, and any clip where a 128-frame branch would run past the declared endpoint. The endpoint and the boundary frames come from the frozen declaration, not from a fixed count of videos. The exporter writes `error_32` through `error_128`, the candidate runtime, and the candidate peak memory. A failed branch stays a failed row.

2. **Tell the human:** "I'm choosing the video list and checking that each one imports cleanly. The working assumption is 15. After I freeze the list, I won't swap a video because a score looks bad."
   Pick the count. Fifteen is the assumption, not a lock. Keep scene families disjoint, leave `r4_new_f` and `scene_d78_0318_3rd` out, and leave every test family out of the label file. Train, validation, and test each need at least one family. A usable split of 15 is 9 train, 3 validation, and 3 test. Confirm each source passes the existing importer and 2 px projection check, and that a 128-frame branch still fits before the shared endpoint. Write `data/scheduler/declaration.json` with family, split, frame ids, query ids, and input hashes.

3. **Tell the human:** "I'm starting the first paid session. I'll time one boundary before I launch the rest, and I'll stop if the full grid will not fit in the cap with time left to download and delete."
   Run one boundary on one train video. Record seconds per Point4D call, disk, and peak memory. Then run only the train and validation videos in the frozen declaration, at every boundary you declared, all six lengths, fixed-48 continuation to the shared endpoint. Do not branch the test videos. Keep every raw pass, the incoming state, and the failure log. Export `data/scheduler/rows.json` with `measured: true`. Hash-check the archive locally, delete the instance, and hand Vivian the rows file, the checksums, and the seconds-per-call. There are no test predictions to hand over.

4. **Tell the human:** "Vivian froze the setting. I'm running it on the validation videos first, then on the test videos, through the same runner as the fixed chunk sizes."
   Run her validation configs through `scripts/run_policy.py` with one warmup and three measured repetitions. Stop and send her the ledgers. After she writes the receipt, run the frozen set on every test video in the declaration: fixed 32, 48, 64, 80, 96, and 128, one seeded random choice among those six, her confidence rule, and `learned_direct` with `configs/learned_direct.json`. Same points, same runner, same hardware. Report the real test runtime even if it misses the validation budget. Do not rerun with a new λ. Back up tracks, manifests, costs, and scores. Delete the instance. Send her the test directories, the ledgers, and the shutdown receipt.

### What you hand Vivian

| When | File |
| --- | --- |
| After the CPU collector | a dry-run collection plan and the exporter's row keys |
| After you both freeze the videos | `data/scheduler/declaration.json` |
| After session 1 | `data/scheduler/rows.json` plus checksums, train and validation only |
| After session 2 | test run directories, ledgers, and the shutdown receipt |

---

## Vivian

### TLDR

You own the scheduler. Gardenia runs Point4D. You teach the code the six chunk sizes, train four small models on the label file she brings back, and wire inference so a live video asks your scheduler for the next chunk. You pick the winner on the validation videos only. Then you score the test runs. You do not start a GPU.

### Tell the human, then work

1. **Tell the human:** "I'm teaching the scheduler the six chunk sizes on the CPU, and adding the inference hook Gardenia will call. It reads the chunk that just finished and returns the next length. It cannot see ground truth."
   Bump the policy contract to version 0.3 in `contracts.py`. The 0.3 menu is only 32, 48, 64, 80, 96, 128. Versions 0.1 and 0.2 stay 48/64 and 32/48/64, so old results do not silently grow new lengths. Extend `scheduler.py` and `scripts/train_scheduler.py` from three error outputs to six. Add `learned_direct` to `policies.py` and `runner.py`. Today any policy name containing `learned` is rejected on purpose. `learned_direct` loads `scheduler.json`, builds `confidence_median`, `confidence_lower_quantile`, and `low_confidence_fraction` from the last chunk, appends the last two accepted chunks for the history models, and returns the argmin over the six lengths. A missing checkpoint raises. A test loads a synthetic `scheduler.json`, checks that all six lengths can be returned, and checks that no ground-truth path is opened. Hand Gardenia the 0.3 length list, the policy name, and a synthetic row file that trains.

2. **Tell the human:** "The video count is Gardenia's. My models read one row per boundary, so I'm not waiting on whether she runs 15 or some other number."
   Suggest families from names, scene metadata, and the CPU occlusion and motion scores if that helps her. Do not use the five-scene fixed-length cohort as untouched test. That cohort was revised after a diagnostic error. She freezes `data/scheduler/declaration.json`. After it exists, do not swap a scene because a score looked bad.

3. **Tell the human:** "Gardenia's label file is back. I'm fitting the four models on the training videos only. λ starts at zero so the models learn error, not a penalty I haven't chosen yet."
   Train linear regression, the small network, the history network, and the depth-3 tree:

```sh
python scripts/train_scheduler.py \
  --rows data/scheduler/rows.json \
  --out outputs/scheduler \
  --lambda 0
```

   If every boundary still prefers one length, say so. That is a finished result. Do not flip on `--allow-constant-label` and call the fit measured. List the validation configs, model name crossed with a small declared set of λ, before you look at which one wins. Send Gardenia that list. The one-step label errors do not pick the winner. A full video rollout does, because one long chunk sets the video's runtime and its memory peak.

4. **Tell the human:** "The validation rollouts are back. I'm freezing the model and the penalty, writing the receipt, and only then asking Gardenia to touch the test videos."
   Choose the lowest validation 3D error whose runtime is at most 1.0× fixed 48. Keep 1.25× and 1.5× as the secondary budgets. Write `configs/learned_direct.json` with the model name, the feature version, λ, the budget it qualified for, and the receipt hash. Also freeze one confidence rule that may return any of the six lengths, using a threshold chosen on validation only. Fixed lengths and the seeded random policy need no threshold. Test videos stay out of this file. Send Gardenia the config and the receipt.

5. **Tell the human:** "The test runs are back. I'm scoring them and making the error-versus-runtime figure the report can use."
   Score every test rollout with the existing scorer. Write one JSON with, per policy and video: mean 3D error, percent of points within 0.1, 0.3, 0.5, and 1.0 m, survival, post-reappearance error, median runtime, runtime ratio against fixed 48, peak allocated and reserved memory, and failure counts. Plot error against runtime. Mark the hindsight best of the six training branches as a diagnostic, separate from `learned_direct`.

### What you hand Gardenia

| When | File |
| --- | --- |
| After the CPU trainer and loader | the 0.3 length tuple, the `learned_direct` name, and a synthetic row that trains |
| After you both freeze the videos | `data/scheduler/declaration.json` |
| Before her second session | the list of validation configs to roll out, not a winner |
| After the validation rollouts | `configs/learned_direct.json` and the selection receipt |

---

## Shared batch

Gardenia freezes the video list before the first paid collection. The working assumption is 15 scene families, split 9 train / 3 validation / 3 test. She can change the count, the frames per clip, and the boundary grid. Vivian’s code does not branch on that choice.

What stays fixed, because the trainer and the inference hook read it:

| Item | Value |
| --- | --- |
| Pilots | `r4_new_f` and `scene_d78_0318_3rd` stay out |
| Split | scene-family disjoint train, validation, and test, each nonempty |
| Label file | train and validation rows only |
| Queries | 32, frozen before any prediction error |
| Resolution, overlap, seed | 294×518, overlap 8, seed 0 |
| Branches | 32, 48, 64, 80, 96, 128 from the same saved state |
| Continuation | fixed 48 to one shared endpoint |
| Scoring | the same points, from `boundary + 128` through that endpoint |
| Training decision | `previous_accepted` only |
| Row | one boundary, six finite errors, confidence from chunks already finished |

The scoring window starts at `boundary + 128` so every branch, including the short ones, is continued until the longest candidate has finished. The shared tail is the comparison. A clip has to be long enough for the last 128-frame branch plus that tail. Rows from the same video are one scene.

## Done

All of these exist, and the GPU is off.

1. Contract 0.3 with menu 32, 48, 64, 80, 96, 128. Old versions keep their old menus.
2. `data/scheduler/rows.json`, `measured: true`, train and validation only, six finite errors per row on the same points and the same later frames.
3. `outputs/scheduler/previous_accepted/scheduler.json` for the four models, one of them marked selected.
4. `scripts/run_policy.py --policy learned_direct` loads that file and returns one of the six lengths without opening ground truth.
5. Every test video in the frozen declaration has been run, three measured repetitions after warmup, for the six fixed lengths, seeded random, the frozen confidence rule, and `learned_direct`.
6. A validation receipt written before any test score, plus the results JSON and the error-versus-runtime figure.
7. Checksums, a shutdown receipt, and no weights, datasets, or credentials in git.

## Stay out of scope

Adaptive overlap, a length per point, backward repair, updating Point4D's weights, and the extend/retry timing. Direct selection is the deployed policy. History features are the last two chunks of the fixed-48 prefix during collection, and the last two accepted chunks during a real rollout. Do not build history by walking backward through hindsight winners. The depth-3 tree stays the shallow model.

## Where the code already is

The 80/96/128 fixed-length measurements are on `origin/part-a/long-context-sweep`. On the two development clips, longer than 64 helped, and 128 was not the winner: robot 96 beat 128, and person 96 and 128 tied. The three-length label collector is on `origin/part-a/scheduler-label-collector`. The four CPU models on `main` still predict only 32, 48, and 64. `runner.py` still refuses a policy whose name contains `learned`. `handoff.py` and the importer still reject lengths outside 32, 48, and 64. Branching 80, 96, and 128 from a saved state is the new collection work.
