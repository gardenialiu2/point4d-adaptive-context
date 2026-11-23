# Scheduler label file

Handoff for the agent that builds the training table. The trainer is `scripts/train_scheduler.py`. It reads one JSON file and fits four CPU models. It does not run Point4D and does not read ground truth except through the six error fields in this file. The number of videos is not part of this file. One row is still one boundary.

A constructed example is `fixtures/scheduler/synthetic_rows.json`. That file has `"measured": false`. A real Point4D table sets `"measured": true`.

## Train

```bash
python scripts/train_scheduler.py \
  --rows data/scheduler/rows.json \
  --out outputs/scheduler \
  --lambda 0.01
```

`--lambda` is meters of 3D error per GiB of peak memory. Omit it only when validation rows are present. The trainer then freezes the smallest value in `0, 0.001, 0.01, 0.05, 0.1` whose validation labels use more than one length. Test rows are rejected. If every checked boundary still prefers one length, the job exits 2 and writes nothing, unless `--allow-constant-label` is set. That override saves a diagnostic fit with `measured` forced false.

Output is `outputs/scheduler/<availability>/scheduler.json`. Rows are grouped by `availability`, and each group is trained separately.

## File

```json
{
  "measured": true,
  "rows": [
    {
      "sequence_id": "pointodyssey-scene-family-clip",
      "split": "train",
      "boundary_index": 1,
      "availability": "previous_accepted",
      "state_id": "incoming-state-id",
      "confidence_median": 0.42,
      "confidence_lower_quantile": 0.21,
      "low_confidence_fraction": 0.33,
      "previous_chunks": [
        {
          "confidence_median": 0.61,
          "confidence_lower_quantile": 0.40,
          "low_confidence_fraction": 0.12,
          "chosen_length": 48
        }
      ],
      "error_32": 0.81,
      "error_48": 0.46,
      "error_64": 0.39,
      "error_80": 0.41,
      "error_96": 0.37,
      "error_128": 0.52,
      "memory_gib": {"32": 17.49, "48": 23.49, "64": 29.51, "80": 35.49, "96": 41.51, "128": 44.39}
    }
  ]
}
```

## Fields the trainer reads

| Field | Required | Meaning |
| --- | --- | --- |
| `measured` | no, default false | `true` only when `error_*` comes from Point4D. The saved scheduler stays `measured: false` if the evidence gate fails. |
| `rows` | yes | One decision per element. At least two rows with `split: "train"` per availability. |
| `split` | yes | `train` or `val`. `test` aborts the job. |
| `availability` | no, default `previous_accepted` | `previous_accepted` for a direct choice before the next run. `standard_pass` for a choice after the 48-frame pass. |
| `confidence_median` | yes | Median Point4D confidence on the chunk the decision is allowed to see. Finite. |
| `confidence_lower_quantile` | yes | 25th percentile of that same confidence. Finite. |
| `low_confidence_fraction` | yes | Fraction of those scores below 0.5. Finite. This threshold is the untuned placeholder, not a tuned policy. |
| `error_32`, `error_48`, `error_64`, `error_80`, `error_96`, `error_128` | yes | Mean 3D error in meters of that candidate, scored on the same frames and the same points. Finite. These are the training targets. |
| `memory_gib` | no | Peak allocated GiB for each length, keys `"32"`, `"48"`, `"64"`, `"80"`, `"96"`, `"128"`. Used only to apply λ. Missing keys fall back to the development-clip peaks below. |
| `previous_chunks` | no | Oldest first. The trainer keeps the last two and treats a missing side as zeros. The first chunk of a video has an empty list. |

Each object in `previous_chunks` needs the same three confidence fields plus `chosen_length`. `chosen_length` is the length Point4D already ran for that earlier chunk: 32, 48, 64, 80, 96, or 128. It is the executed length, not the hindsight label and not the length this row is trying to predict. The trainer scales it by 128.

`sequence_id`, `boundary_index`, and `state_id` are not read. Include them anyway so a row can be matched back to the Point4D pass.

## What one row is

One row is one boundary of one clip. The six errors are the six branches launched from the same saved state and scored on the same later frames. The confidence fields come only from chunks that have already finished:

- `previous_accepted`: the chunk that was kept. Its confidence is the current triple of numbers. `previous_chunks` holds the one or two chunks before that.
- `standard_pass`: the 48-frame candidate that was just run. Its confidence is the current triple. `previous_chunks` still holds earlier accepted chunks, not the 64-frame alternative and not the continuation.

Do not put ground truth, visibility, occlusion length, or future-chunk confidence in the row. Do not build `previous_chunks` by walking backward through hindsight winners.

## Default memory

If `memory_gib` is omitted, the trainer uses the peak allocated memory from the two development clips at 294×518 with 32 queries:

| Length | GiB |
| --- | ---: |
| 32 | 17.488483905792236 |
| 48 | 23.49443292617798 |
| 64 | 29.50709295272827 |
| 80 | 35.492900371551514 |
| 96 | 41.51117563247681 |
| 128 | 44.38924741744995 |

Replace these when the resolution or the query count changes. Memory in the penalty is peak GiB for that length, not runtime.

## Models fit from this file

All four read the error targets. `linear` and `mlp` read only the current three confidence numbers. `history_mlp` and `history_tree` also read the last two `previous_chunks`. The tree depth defaults to 3. After prediction, the choice is

```text
argmin over {32, 48, 64, 80, 96, 128} of (predicted error + lambda * memory_gib)
```

Keep `r4_new_f` and `scene_d78_0318_3rd` out of this file. They are development clips. Validation scene families choose λ. Test scenes stay out of the file until λ and the selected model are frozen.
