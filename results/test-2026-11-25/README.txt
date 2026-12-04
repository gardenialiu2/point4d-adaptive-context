Test results, 2026-11-26 UTC.

These are the four saved schedulers (linear, mlp, history_mlp, history_tree) plus fixed 48.
They use the six-feature models: three confidence summaries plus median speed, confidence drop, and overlap disagreement.
Lambdas were frozen from the validation-boundary sweep before these videos were scored: history_tree 0.05 meters per GiB, the other three 0.
Single pass, no warmup. Each clip is the first 1000 frames, not the full reserved video.
ani12_new_f is diagnostic only. Its projection check failed the 2 px gate, so it is not part of the primary comparison.
Peak memory is reported and was not used to pick a winner after seeing these scores.
