#!/usr/bin/env python3
"""One CPU fit: gap versus fixed 48, full length menu, plus three comparisons.

The five live summaries stay. The dead confidence fraction stays out. Three
extra comparisons are computed from those summaries, with constants fixed
before looking at the held-out moments:

- confidence spread relative to the chunk's own median
- overlap disagreement divided by motion, with 5 mm/frame added so a stopped
  point does not explode
- change in confidence, overlap, and speed versus the previous chunk

The model predicts meters versus fixed 48. That baseline column is set back
to 0 after prediction. Lambda is applied only when a row becomes a length.
A leaf must cover 8 training rows, so one outlier cannot become a rule.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adaptive_point4d.cost_chooser import train_runtime_table  # noqa: E402
from adaptive_point4d.scheduler import (  # noqa: E402
    DecisionTreeErrorModel,
    LinearErrorModel,
    feature_matrix,
)

MENU = (32, 48, 64, 80, 96, 128)
BASE = (
    "confidence_median",
    "confidence_lower_quantile",
    "median_speed_m",
    "confidence_drop",
    "overlap_disagreement_m",
)
ENGINEERED = (
    "confidence_relative_spread",
    "overlap_per_motion",
    "confidence_change",
    "overlap_change",
    "speed_change",
)
FULL_NAMES = BASE + ENGINEERED
LAMBDAS = (0.0, 0.05)
GAIN_GATE_M = 0.05
MOTION_FLOOR_M = 0.005
CONFIDENCE_FLOOR = 1.0


def load_rows() -> list[dict]:
    payload = json.loads((ROOT / "results/v1v2-2026-11-29/new_target_rows.json").read_text())
    return [row for row in payload["rows"] if row["sequence_id"] != "r0_new_f_"]


def enrich_chunk(chunk: dict, prior: dict | None) -> dict:
    values = {name: float(chunk[name]) for name in BASE}
    median = values["confidence_median"]
    speed = values["median_speed_m"]
    overlap = values["overlap_disagreement_m"]
    values["confidence_relative_spread"] = (median - values["confidence_lower_quantile"]) / max(abs(median), CONFIDENCE_FLOOR)
    values["overlap_per_motion"] = overlap / (speed + MOTION_FLOOR_M)
    if prior is None:
        values["confidence_change"] = 0.0
        values["overlap_change"] = 0.0
        values["speed_change"] = 0.0
    else:
        values["confidence_change"] = median - prior["confidence_median"]
        values["overlap_change"] = overlap - prior["overlap_disagreement_m"]
        values["speed_change"] = speed - prior["median_speed_m"]
    if "chosen_length" in chunk:
        values["chosen_length"] = int(chunk["chosen_length"])
    return values


def enrich_row(row: dict) -> dict:
    history = []
    prior = None
    for chunk in list(row.get("previous_chunks") or []):
        history.append(enrich_chunk(chunk, prior))
        prior = history[-1]
    enriched = enrich_chunk(row, prior)
    enriched["previous_chunks"] = history
    enriched["sequence_id"] = row["sequence_id"]
    enriched["split"] = row["split"]
    enriched["boundary_index"] = row["boundary_index"]
    for length in MENU:
        enriched[f"error_{length}"] = float(row[f"error_{length}"])
    return enriched


def gaps(rows: list[dict]) -> np.ndarray:
    return np.array(
        [[float(row[f"error_{length}"]) - float(row["error_48"]) for length in MENU] for row in rows],
        dtype=float,
    )


def feature_name(index: int, names: tuple[str, ...]) -> str:
    block = len(names) + 2
    if index < len(names):
        return "current." + names[index]
    slot, offset = divmod(index - len(names), block)
    which = "older" if slot == 0 else "newer"
    if offset < len(names):
        return f"history_{which}." + names[offset]
    if offset == len(names):
        return f"history_{which}.length/128"
    return f"history_{which}.present"


def walk(node: dict, names: tuple[str, ...], lines: list[str], depth: int = 0) -> None:
    pad = "  " * depth
    if node["leaf"]:
        values = node["value"]
        best = MENU[int(np.argmin(values))]
        shown = ", ".join(f"{length}:{value:+.3f}" for length, value in zip(MENU, values))
        lines.append(f"{pad}leaf n={node['count']} picks={best}  {shown}")
        return
    lines.append(f"{pad}if {feature_name(node['feature'], names)} <= {node['threshold']:.4g}")
    walk(node["left"], names, lines, depth + 1)
    lines.append(f"{pad}else")
    walk(node["right"], names, lines, depth + 1)


def choose(predicted: np.ndarray, seconds: np.ndarray, lam: float, rule: str) -> int:
    predicted = np.array(predicted, dtype=float, copy=True)
    predicted[MENU.index(48)] = 0.0
    score = predicted + lam * seconds
    if rule == "plain":
        return int(MENU[int(np.argmin(score))])
    qualifying = [index for index, length in enumerate(MENU) if length == 48 or predicted[index] <= -GAIN_GATE_M]
    if len(qualifying) == 1:
        return 48
    return int(MENU[qualifying[int(np.argmin(score[qualifying]))]])


def score_choices(rows: list[dict], choices: list[int]) -> dict:
    errors = np.array([float(row[f"error_{choice}"]) for row, choice in zip(rows, choices)], dtype=float)
    fixed = np.array([float(row["error_48"]) for row in rows], dtype=float)
    return {
        "mean_error_m": float(errors.mean()),
        "fixed_48_mean_error_m": float(fixed.mean()),
        "saved_vs_48_m": float(fixed.mean() - errors.mean()),
        "length_counts": {str(length): int(choices.count(length)) for length in MENU},
        "rows_not_48": int(sum(choice != 48 for choice in choices)),
    }


def summarize(predicted: np.ndarray, rows: list[dict], seconds: np.ndarray) -> dict:
    report = {}
    for lam in LAMBDAS:
        for rule in ("plain", "gate_5cm"):
            choices = [choose(row_pred, seconds, lam, rule) for row_pred in predicted]
            report[f"lambda_{lam}_{rule}"] = score_choices(rows, choices)
    return report


def controls(rows: list[dict]) -> dict:
    errors = np.array([[float(row[f"error_{length}"]) for length in MENU] for row in rows], dtype=float)
    fixed = errors[:, MENU.index(48)]
    oracle = errors.min(axis=1)
    report = {
        "fixed_48_m": float(fixed.mean()),
        "oracle_m": float(oracle.mean()),
        "oracle_saved_m": float(fixed.mean() - oracle.mean()),
    }
    for length, column in zip(MENU, errors.T):
        report[f"always_{length}_m"] = float(column.mean())
        report[f"always_{length}_saved_m"] = float(fixed.mean() - column.mean())
    return report


def fit_pair(train: list[dict], names: tuple[str, ...]):
    y_train = gaps(train)
    linear = LinearErrorModel().fit(feature_matrix(train, False, names, require_measured=True), y_train)
    tree = DecisionTreeErrorModel(max_depth=3, min_leaf=8).fit(
        feature_matrix(train, True, names, require_measured=True),
        y_train,
    )
    return linear, tree


def predict_pair(linear, tree, rows: list[dict], names: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    linear_pred = linear.predict(feature_matrix(rows, False, names, require_measured=True))
    tree_pred = tree.predict(feature_matrix(rows, True, names, require_measured=True))
    return linear_pred, tree_pred


def median_leaf_predictions(tree: DecisionTreeErrorModel, train_x: np.ndarray, train_y: np.ndarray, rows_x: np.ndarray) -> np.ndarray:
    """Keep the mean-fit splits. Score each leaf by its median gap, not its mean."""

    buckets: dict[int, list[int]] = {}

    def assign(node: dict, row: np.ndarray, index: int) -> None:
        if node["leaf"]:
            buckets.setdefault(id(node), []).append(index)
            return
        child = node["left"] if row[node["feature"]] <= node["threshold"] else node["right"]
        assign(child, row, index)

    for index, row in enumerate(train_x):
        assign(tree.root, row, index)
    lookup = {node_id: np.median(train_y[np.array(indices)], axis=0) for node_id, indices in buckets.items()}

    def value(node: dict, row: np.ndarray) -> np.ndarray:
        if node["leaf"]:
            return lookup[id(node)]
        child = node["left"] if row[node["feature"]] <= node["threshold"] else node["right"]
        return value(child, row)

    return np.vstack([value(tree.root, row) for row in rows_x])


def leave_one_sequence_out(train: list[dict], names: tuple[str, ...], seconds: np.ndarray) -> dict:
    sequences = sorted({row["sequence_id"] for row in train})
    pooled: dict[str, list[int]] = {f"lambda_{lam}_{rule}": [] for lam in LAMBDAS for rule in ("plain", "gate_5cm")}
    pooled_rows: list[dict] = []
    per_sequence = {}
    for sequence in sequences:
        held = [row for row in train if row["sequence_id"] == sequence]
        rest = [row for row in train if row["sequence_id"] != sequence]
        _, tree = fit_pair(rest, names)
        predicted = tree.predict(feature_matrix(held, True, names, require_measured=True))
        per_sequence[sequence] = {"rows": len(held)}
        for lam in LAMBDAS:
            for rule in ("plain", "gate_5cm"):
                choices = [choose(row_pred, seconds, lam, rule) for row_pred in predicted]
                key = f"lambda_{lam}_{rule}"
                pooled[key].extend(choices)
                per_sequence[sequence][key] = score_choices(held, choices)["saved_vs_48_m"]
        pooled_rows.extend(held)
    overall = {key: score_choices(pooled_rows, choices) for key, choices in pooled.items()}
    return {"per_sequence_saved_m": per_sequence, "pooled": overall}


def main() -> None:
    raw = load_rows()
    rows = [enrich_row(row) for row in raw]
    train = [row for row in rows if row["split"] == "train"]
    validation = [row for row in rows if row["split"] == "val"]
    if len(train) != 88 or len(validation) != 20:
        raise SystemExit(f"expected 88 train and 20 val, got {len(train)} and {len(validation)}")
    seconds_table = train_runtime_table(raw, "branch_runtime_s")
    seconds = np.array([seconds_table[str(length)] for length in MENU], dtype=float)
    specs = {
        "five_features": BASE,
        "engineered": FULL_NAMES,
    }
    output = {
        "menu": list(MENU),
        "target": "error(length) - error(48), and the 48 prediction is set to 0",
        "tree": "depth 3, min_leaf 8",
        "motion_floor_m_per_frame": MOTION_FLOOR_M,
        "confidence_floor": CONFIDENCE_FLOOR,
        "gain_gate_m": GAIN_GATE_M,
        "train_rows": len(train),
        "validation_rows": len(validation),
        "validation_videos": sorted({row["sequence_id"] for row in validation}),
        "train_mean_branch_runtime_s": {str(length): float(value) for length, value in zip(MENU, seconds)},
        "controls": {"train": controls(train), "validation": controls(validation)},
        "models": {},
    }
    out_dir = ROOT / "results" / "cpu-refit-full-menu-2026-11-30"
    out_dir.mkdir(parents=True, exist_ok=True)
    for spec, names in specs.items():
        linear, tree = fit_pair(train, names)
        linear_val, tree_val = predict_pair(linear, tree, validation, names)
        tree_lines: list[str] = []
        walk(tree.root, names, tree_lines)
        output["models"][spec] = {
            "features": list(names),
            "tree_text": tree_lines,
            "validation": {
                "linear": summarize(linear_val, validation, seconds),
                "history_tree": summarize(tree_val, validation, seconds),
            },
            "train": {
                "history_tree": summarize(
                    tree.predict(feature_matrix(train, True, names, require_measured=True)),
                    train,
                    seconds,
                )
            },
        }
        (out_dir / f"{spec}_linear.json").write_text(json.dumps(linear.to_dict()) + "\n")
        (out_dir / f"{spec}_history_tree.json").write_text(json.dumps(tree.to_dict()) + "\n")
        if spec == "five_features":
            train_x = feature_matrix(train, True, names, require_measured=True)
            median_val = median_leaf_predictions(tree, train_x, gaps(train), feature_matrix(validation, True, names, require_measured=True))
            output["models"][spec]["validation"]["history_tree_median_leaf"] = summarize(median_val, validation, seconds)
        if spec == "engineered":
            output["models"][spec]["leave_one_training_sequence_out"] = leave_one_sequence_out(train, names, seconds)
    (out_dir / "summary.json").write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
