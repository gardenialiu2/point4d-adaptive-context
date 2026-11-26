vivian-11-25 data

Track features added to the saved Point4D passes: median point speed, the drop in confidence from the start of the chunk to the end, and the disagreement with the previous chunk on the overlap. Ground truth was not used.

The four models were fit on the training boundaries only. For each model the lambda below is the one with the lowest error on the 20 validation boundaries. All four are still higher error than always using 48 on those boundaries.

Full-video test was not run. The occlusion ranking was not finished, so there is no top-5 list and that run was not started.

See lambda_selection.json and scheduler.json.
