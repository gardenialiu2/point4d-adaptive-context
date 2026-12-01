#!/usr/bin/env python3
"""C3: leave-one-training-video-out ablations of the gap tree. CPU only.

Each training video is held out in turn. The model is fit on the other
videos and chooses a length for every held-out boundary. Choices are scored
with the measured one-step errors in the rows file, so these are offline
estimates under fixed-48 continuation, not full-video rollouts.

    python scripts/ablate_scheduler_lovo.py \
        --rows results/v1v2-2026-11-29/new_target_rows.json \
        --out results/diagnostics-2026-12-01/c3_lovo_ablation.json

The rows file is the one ``scripts/fit_full_menu_gap.py`` reads. ``r0_new_f_``
is dropped, as in that fit. Only ``split == "train"`` rows are used.

Variants change one thing against the deployed recipe (five features, history,
depth 3, min leaf 8, median leaf, full menu, lambda 0):

    deployed            the recipe above
    mean_leaf           leaf value is the mean gap
    confidence_only     confidence median, lower quantile, confidence drop
    motion_only         median speed, overlap disagreement
    no_history          current chunk only
    min_leaf_16/32      larger leaves
    short_menu          choose only among 32, 48, 64
    gate_5cm            stay at 48 unless predicted at least 5 cm better
    linear              linear model on the current chunk

Controls, also leave-one-video-out:

    always_48           the baseline; saves 0 by definition
    best_fixed_on_rest  the single length with the lowest mean error on the other videos
    hindsight           the best measured length per row; a ceiling, not a policy
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import fit_full_menu_gap as recipe  # noqa: E402
from adaptive_point4d.scheduler import (  # noqa: E402
    DecisionTreeErrorModel,
    LinearErrorModel,
    feature_matrix,
)

MENU = recipe.MENU
FIVE = recipe.BASE
SHORT_MENU = (32, 48, 64)
VARIANTS = {
    "deployed": {},
    "mean_leaf": {"leaf": "mean"},
    "confidence_only": {"names": ("confidence_median", "confidence_lower_quantile", "confidence_drop")},
    "motion_only": {"names": ("median_speed_m", "overlap_disagreement_m")},
    "no_history": {"history": False},
    "min_leaf_16": {"min_leaf": 16},
    "min_leaf_32": {"min_leaf": 32},
    "short_menu": {"menu": SHORT_MENU},
    "gate_5cm": {"rule": "gate_5cm"},
    "linear": {"model": "linear", "history": False},
}


def settings(overrides: dict) -> dict:
    merged = {"names": FIVE, "history": True, "min_leaf": 8, "leaf": "median",
              "menu": MENU, "rule": "plain", "model": "tree"}
    merged.update(overrides)
    return merged


def predict(train: list[dict], held: list[dict], spec: dict) -> np.ndarray:
    names = spec["names"]
    targets = recipe.gaps(train)
    train_x = feature_matrix(train, spec["history"], names, require_measured=True)
    held_x = feature_matrix(held, spec["history"], names, require_measured=True)
    if spec["model"] == "linear":
        return LinearErrorModel().fit(train_x, targets).predict(held_x)
    tree = DecisionTreeErrorModel(max_depth=3, min_leaf=spec["min_leaf"]).fit(train_x, targets)
    if spec["leaf"] == "median":
        return recipe.median_leaf_predictions(tree, train_x, targets, held_x)
    return tree.predict(held_x)


def choose(prediction: np.ndarray, spec: dict) -> int:
    values = np.array(prediction, dtype=float, copy=True)
    values[MENU.index(48)] = 0.0
    allowed = [index for index, length in enumerate(MENU) if length in spec["menu"]]
    if spec["rule"] == "gate_5cm":
        allowed = [index for index in allowed if MENU[index] == 48 or values[index] <= -recipe.GAIN_GATE_M]
    best = min(allowed, key=lambda index: values[index])
    return int(MENU[best])


def score(rows: list[dict], choices: list[int]) -> dict:
    chosen = np.array([row[f"error_{choice}"] for row, choice in zip(rows, choices)], dtype=float)
    fixed = np.array([row["error_48"] for row in rows], dtype=float)
    best = np.array([min(row[f"error_{length}"] for length in MENU) for row in rows], dtype=float)
    saved = fixed - chosen
    return {
        "rows": len(rows),
        "saved_vs_48_m": float(saved.mean()),
        "median_saved_vs_48_m": float(np.median(saved)),
        "regret_vs_hindsight_m": float((chosen - best).mean()),
        "rows_better_than_48_by_5cm": int((saved >= 0.05).sum()),
        "rows_worse_than_48_by_5cm": int((saved <= -0.05).sum()),
        "rows_not_48": int(sum(choice != 48 for choice in choices)),
        "length_counts": {str(length): int(choices.count(length)) for length in MENU},
    }


def video_bootstrap(per_video: dict[str, float], seed: int = 0, draws: int = 5000) -> list[float] | None:
    values = np.array(list(per_video.values()), dtype=float)
    if len(values) < 3:
        return None
    generator = np.random.default_rng(seed)
    means = generator.choice(values, size=(draws, len(values)), replace=True).mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def evaluate(train: list[dict], chooser) -> dict:
    videos = sorted({row["sequence_id"] for row in train})
    pooled_rows: list[dict] = []
    pooled_choices: list[int] = []
    per_video: dict[str, float] = {}
    for video in videos:
        held = [row for row in train if row["sequence_id"] == video]
        rest = [row for row in train if row["sequence_id"] != video]
        choices = chooser(rest, held)
        pooled_rows.extend(held)
        pooled_choices.extend(choices)
        per_video[video] = score(held, choices)["saved_vs_48_m"]
    report = score(pooled_rows, pooled_choices)
    report["per_video_saved_vs_48_m"] = per_video
    report["videos_better_than_48"] = int(sum(value > 0 for value in per_video.values()))
    report["video_mean_saved_vs_48_m"] = float(np.mean(list(per_video.values())))
    report["video_bootstrap_95_m"] = video_bootstrap(per_video)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    payload = json.loads(args.rows.read_text())
    raw = [row for row in payload["rows"] if row["sequence_id"] != "r0_new_f_"]
    train = [recipe.enrich_row(row) for row in raw if row["split"] == "train"]
    if len({row["sequence_id"] for row in train}) < 3:
        raise SystemExit("need at least three training videos")

    results: dict[str, dict] = {}
    results["always_48"] = evaluate(train, lambda rest, held: [48] * len(held))

    def best_fixed(rest, held):
        means = {length: np.mean([row[f"error_{length}"] for row in rest]) for length in MENU}
        return [min(means, key=means.get)] * len(held)

    results["best_fixed_on_rest"] = evaluate(train, best_fixed)
    results["hindsight"] = evaluate(
        train, lambda rest, held: [min(MENU, key=lambda length: row[f"error_{length}"]) for row in held]
    )
    for name, overrides in VARIANTS.items():
        spec = settings(overrides)
        results[name] = evaluate(
            train, lambda rest, held, spec=spec: [choose(prediction, spec) for prediction in predict(rest, held, spec)]
        )

    output = {
        "note": "Leave-one-training-video-out, one-step errors under fixed-48 continuation. "
                "Positive saved_vs_48_m is better than always 48. Not a full-video rollout.",
        "rows_file": str(args.rows),
        "train_rows": len(train),
        "train_videos": sorted({row["sequence_id"] for row in train}),
        "deployed_recipe": {key: (list(value) if isinstance(value, tuple) else value) for key, value in settings({}).items()},
        "results": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2) + "\n")

    print(f"{'variant':20} {'saved cm':>9} {'median':>7} {'regret':>7} {'not48':>6} {'videos+':>8}  95% CI (video bootstrap, cm)")
    for name, report in results.items():
        interval = report["video_bootstrap_95_m"]
        shown = f"[{100 * interval[0]:+.1f}, {100 * interval[1]:+.1f}]" if interval else "n/a"
        print(f"{name:20} {100 * report['saved_vs_48_m']:+9.1f} {100 * report['median_saved_vs_48_m']:+7.1f} "
              f"{100 * report['regret_vs_hindsight_m']:7.1f} {report['rows_not_48']:6d} "
              f"{report['videos_better_than_48']:>3}/{len(report['per_video_saved_vs_48_m']):<4}  {shown}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
