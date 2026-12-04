# Adaptive temporal context for Point4D

Gardenia Liu and Vivian Hui. CS2883R final project, Harvard, Fall 2026.

**Paper:** [report.pdf](report.pdf) (LaTeX source and a copy of the PDF: [report/](report/))

[Point4D](https://github.com/point-4d/Point4D) tracks 3D points through long videos in fixed 48-frame chunks. This project trains a small decision tree that picks the length of each next chunk (32 to 128 frames) from Point4D's own confidence and motion, and compares it with fixed chunk lengths on PointOdyssey.

## What's in this repo

| Folder | Contents |
| --- | --- |
| `report/` | The paper's LaTeX source and bibliography, with a copy of the PDF. |
| `src/adaptive_point4d/` | The scheduler, features, policies, scoring and the Point4D runner. |
| `scripts/` | Command-line steps: preparing PointOdyssey clips, collecting training labels, fitting the scheduler, and running validation, test and diagnostic batches. |
| `configs/` | Policy and experiment settings. The final scheduler (the six-length tree) is in `configs/validation-2026-11-30/median_tree/`. |
| `results/` | Saved outputs of every run. The paper's test numbers come from `results/test-13-1000-2026-11-30/` and `results/test-13-1000-fixed64-2026-11-30/`; validation is in `results/validation-5-2026-11-30/`. |
| `tests/`, `fixtures/` | Unit tests and the small sample inputs they use. |
| `docs/` | `FINAL_PROJECT_STATUS.md` records the final method and results; `AI_USAGE.md` logs AI assistance; `experiment-log/` holds the working notes and plans from during the project; `course/` has the proposal and the December 2 presentation. |

## Running the tests

```bash
pip install -e ".[test]"
pytest
```

The tests run on a laptop. The tracking runs themselves need a GPU and the Point4D checkpoint; see `docs/FINAL_PROJECT_STATUS.md` and `docs/experiment-log/` for how each experiment was run.
