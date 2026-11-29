# Gardenia: cohort preparation started

The initial [exposure register](../results/cohort-prep-20261129/known_exposures.json) records 29 known sequence IDs from the audited training/validation exports, development clips, earlier fixed-length cohort, original reserved/diagnostic clips, and Vivian's occlusion selection. Every listed sequence is excluded from a fresh test cohort. Related camera views must follow the same scene-family exclusion.

This is the first G2 artifact. It is incomplete: unlisted videos are not automatically fresh, provisional family names require metadata checks, and no new validation/test split is frozen yet. It uses exposure records rather than tracking errors. No GPU job has started.

## What can proceed now

Gardenia can enumerate the annotation pool, verify scene families and RGB/frame mappings, prepare ordinary/heavy candidate cohorts, and build the mixed-history collector. These do not depend on Vivian refitting a model. Before new GPU labels are collected, use one agreed feature/scoring contract. Full-policy evaluation requires her frozen policy files.

## Reuse Vivian's existing work

Vivian already implemented the added features and fitted the four schedulers in the earlier experiment. The redesign needs changed labels for the earlier post-decision frames and, later, features for newly collected histories. Existing feature rows can be reused after checking matching state IDs and definitions; they do not need extraction merely because a handoff was packaged.

The pinned earlier selection receipt (`results/vivian-11-25/lambda_selection.json` on `scheduler-improved`, commit 29b846f974aff4360b9b4291376b5fcbda52a9c3) records 118 available train/validation rows and says the two replacement boundaries 15/17 lacked matching tracks at that time. This is a separate exclusion stage from the original collection's two delayed-window-unscorable attempts (18/20). G1 now provides both replacements. Confirm the actual training run's row hashes before attributing a sample count to any historical model.
