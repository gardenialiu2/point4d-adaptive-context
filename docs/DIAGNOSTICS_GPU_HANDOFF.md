# GPU handoff: December 1 diagnostics

For the agent with Thunder access. Background and the reason for each run are in `docs/DIAGNOSTICS_PLAN_2026-12-01.md`. This file is the procedure.

Branch: `gardenia/diagnostics-20261201`. Do not merge it. Do not push to `main`.

## Budget and limits

- Spending cap: $5 total across all instances. Stop and ask Gardenia before going over.
- Two instances: one A6000, one A100 80 GB. One job per GPU at a time.
- Do not stop, delete, or reuse any instance you did not create for this task.
- These runs are diagnostics. Do not refit, retune, or change any policy, config, or λ.

## Steps

1. Create the two instances. Record their IDs, GPU type, and start time.

2. On each instance:

   ```sh
   git clone -b gardenia/diagnostics-20261201 https://github.com/gardenialiu2/point4d-adaptive-context.git
   cd point4d-adaptive-context
   mkdir -p outputs
   bash scripts/remote_diagnostics_setup.sh 2>&1 | tee outputs/setup.log
   ```

   It installs pinned packages, downloads the checkpoint and the PointOdyssey test archive from Hugging Face, extracts the 13 clips, and runs the check. Success ends with `CHECK_DONE` and `"passed": true` in `results/diagnostics-2026-12-01/check/check.json`.

3. If the check fails on an instance, do not run groups there. On the A100: delete it, start a second A6000, and run G3 and G4 there instead. If fixed 128 runs out of memory on the A6000, record the failure and continue with the rest.

4. Run the groups. Use `nohup` or `tmux` so a dropped connection does not kill them.

   A6000:

   ```sh
   .venv/bin/python -u scripts/run_diagnostics.py G1 2>&1 | tee outputs/G1.log
   .venv/bin/python -u scripts/run_diagnostics.py G2 2>&1 | tee outputs/G2.log
   .venv/bin/python -u scripts/run_diagnostics.py G5 2>&1 | tee outputs/G5.log
   ```

   A100 80 GB:

   ```sh
   .venv/bin/python -u scripts/run_diagnostics.py G3 2>&1 | tee outputs/G3.log
   .venv/bin/python -u scripts/run_diagnostics.py G4 2>&1 | tee outputs/G4.log
   ```

   A rerun of the same command skips finished runs. `ani12_new_f` is expected to be skipped by the projection check.

5. On the A6000, after G2 finishes:

   ```sh
   .venv/bin/python scripts/clip_difficulty.py \
     --prepared results/diagnostics-2026-12-01/prepared \
     --results results/test-13-1000-2026-11-30/summary.json \
               results/test-13-1000-fixed64-2026-11-30/summary.json \
               results/diagnostics-2026-12-01/G2/summary.json \
     --out results/diagnostics-2026-12-01/clip_difficulty.json
   ```

   Run it again on the A100 output later if you want G3 included, or copy `G3/summary.json` across first.

6. Copy `results/diagnostics-2026-12-01/` and `outputs/*.log` off each instance. Check that every `metrics.json` you expect is there and that the copy opens locally. Leave out `results/diagnostics-2026-12-01/prepared/` if it is large. It can be rebuilt.

7. Delete both instances. Confirm they are gone.

8. Commit the results to `gardenia/diagnostics-20261201`, under `results/diagnostics-2026-12-01/`, and push. Do not commit datasets, checkpoints, or credentials.

## Expected run counts

| Group | Runs | Instance | Rough time |
| --- | ---: | --- | --- |
| check | 1 | each | 3 min |
| G1 | 13 | A6000 | 25 min |
| G2 | 39 | A6000 | 1.5 h |
| G5 | 40 | A6000 | 1.5 h |
| G3 | 26 | A100 | 1 h |
| G4 | 39 | A100 | 1.5 h |

Counts include `ani12_new_f`, which is skipped.

## Report back

- Instance IDs, GPU types, total hours, and total cost.
- Both `check.json` results.
- The `policies` block of each group's `summary.json`.
- Any skipped clip or failed run, with the error.
- Confirmation that both instances are deleted.
- The commit hash with the results.
