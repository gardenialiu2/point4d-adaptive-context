# What Part B does while Part A is still running Point4D

Part B owns data, scoring, and the decision rules. Part A owns the GPU runs. The learned scheduler waits until a real 48-versus-64 comparison shows that the longer chunk sometimes helps and sometimes does not.

## Do this now

1. Send Part A `fixtures/part_b/`. That folder is the file format. Their first real chunk result should match `chunk_result_48.json`: global frame ids, query ids, aligned tracks, confidence, the window list, and a cost record.
2. Pick a few annotated synthetic clips, not the full PointOdyssey download. One moving object, with known 3D tracks and visibility.
3. Write one real sequence manifest in the same shape as `fixtures/part_b/sequence_manifest.json`. Put the ground-truth path in `annotation_path`. Keep every version of one scene in a single train, val, or test split.
4. Mark each clip with a condition: no occlusion, a short occlusion that both 48 and 64 can see past, a reappearance that only 64 reaches, or an occlusion longer than both. Say whether the clip was selected from a dataset or rendered on purpose.
5. Agree on one short clip as the first shared run. Part A runs frozen Point4D on it. Part B scores that file with `scripts/evaluate.py` before anyone launches a sweep.

## Do this when the first real file arrives

Score the fixed 48 run and the fixed 64 run on the same frames and the same points. Record whether 64 helps, hurts, or changes little, and record runtime and peak memory. A missing runtime means the run is not ready to compare. The numbers in `fixtures/part_b/label_reappearance.json` are a constructed check of the math, not a Point4D result.

## Leave for later

Do not train the scheduler yet. A model fit to the synthetic fixture would only repeat the error we inserted by hand. Training starts after paired runs from the same saved state show that the benefit of 64 varies, and that confidence predicts that benefit.

Also leave adaptive overlap, a different length for every point, and backward repair. Those are outside the current experiment.
