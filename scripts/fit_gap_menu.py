#!/usr/bin/env python3
"""CPU refit: gap versus fixed 48, menu 32/48/64, no dead confidence fraction.

The model predicts meters saved or lost versus fixed 48. Lambda is not in the
fit. It is applied only when a validation row is turned into a length.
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

MENU = (32, 48, 64)
NAMES = (
    "confidence_median",
    "confidence_lower_quantile",
    "median_speed_m",
    "confidence_drop",
    "overlap_disagreement_m",
)
LAMBDAS = (0.0, 0.01, 0.05, 0.1)
GAIN_GATE_M = 0.05
BLOCK = len(NAMES) + 2


def load_rows() -> list[dict]:
    payload = json.loads((ROOT / "results/v1v2-2026-11-29/new_target_rows.json").read_text())
    return [row for row in payload["rows"] if row["sequence_id"] != "r0_new_f_"]


def gaps(rows: list[dict]) -> np.ndarray:
    return np.array(
        [[float(row[f"error_{length}"]) - float(row["error_48"]) for length in MENU] for row in rows],
        dtype=float,
    )


def feature_name(index: int) -> str:
    if index < len(NAMES):
        return "current." + NAMES[index]
    slot, offset = divmod(index - len(NAMES), BLOCK)
    which = "older" if slot == 0 else "newer"
    if offset < len(NAMES):
        return f"history_{which}." + NAMES[offset]
    if offset == len(NAMES):
        return f"history_{which}.length/128"
    return f"history_{which}.present"


def walk(node: dict, lines: list[str], depth: int = 0) -> None:
    pad = "  " * depth
    if node["leaf"]:
        values = node["value"]
        best = MENU[int(np.argmin(values))]
        shown = ", ".join(f"{length}:{value:+.3f}" for length, value in zip(MENU, values))
        lines.append(f"{pad}leaf n={node['count']} picks={best}  {shown}")
        return
    lines.append(f"{pad}if {feature_name(node['feature'])} <= {node['threshold']:.4g}")
    walk(node["left"], lines, depth + 1)
    lines.append(f"{pad}else")
    walk(node["right"], lines, depth + 1)


def choose(predicted: np.ndarray, seconds: np.ndarray, lam: float, rule: str) -> int:
    score = predicted + lam * seconds
    if rule == "plain":
        return int(MENU[int(np.argmin(score))])
    qualifying = [index for index, length in enumerate(MENU) if length == 48 or predicted[index] <= -GAIN_GATE_M]
    if len(qualifying) == 1:
        return 48
    return int(MENU[qualifying[int(np.argmin(score[qualifying]))]])


def summarize(model_name: str, predicted: np.ndarray, rows: list[dict], seconds: np.ndarray) -> dict:
    report = {}
    for lam in LAMBDAS:
        for rule in ("plain", "gate_5cm"):
            choices = [choose(row_pred, seconds, lam, "plain" if rule == "plain" else "gate_5cm") for row_pred in predicted]
            errors = [float(row[f"error_{choice}"]) for row, choice in zip(rows, choices)]
            fixed = [float(row["error_48"]) for row in rows]
            counts = {str(length): choices.count(length) for length in MENU}
            report[f"lambda_{lam}_{rule}"] = {
                "length_counts": counts,
                "mean_error_m": float(np.mean(errors)),
                "fixed_48_mean_error_m": float(np.mean(fixed)),
                "rows_not_48": int(sum(choice != 48 for choice in choices)),
            }
    return report


def main() -> None:
    rows = load_rows()
    train = [row for row in rows if row["split"] == "train"]
    validation = [row for row in rows if row["split"] == "val"]
    if len(train) != 88 or len(validation) != 20:
        raise SystemExit(f"expected 88 train and 20 val, got {len(train)} and {len(validation)}")
    y_train = gaps(train)
    linear = LinearErrorModel().fit(feature_matrix(train, False, NAMES, require_measured=True), y_train)
    tree = DecisionTreeErrorModel(max_depth=3).fit(
        feature_matrix(train, True, NAMES, require_measured=True),
        y_train,
    )
    seconds_table = train_runtime_table(train, "branch_runtime_s")
    seconds = np.array([seconds_table[str(length)] for length in MENU], dtype=float)
    tree_lines: list[str] = []
    walk(tree.root, tree_lines)
    output = {
        "menu": list(MENU),
        "features": list(NAMES),
        "target": "error(length) - error(48)",
        "gain_gate_m": GAIN_GATE_M,
        "train_rows": len(train),
        "validation_rows": len(validation),
        "train_mean_branch_runtime_s": {str(length): float(value) for length, value in zip(MENU, seconds)},
        "tree": tree_lines,
        "validation": {},
    }
    for name, model, history in (("linear", linear, False), ("history_tree", tree, True)):
        predicted = model.predict(feature_matrix(validation, history, NAMES, require_measured=True))
        output["validation"][name] = summarize(name, predicted, validation, seconds)
    out_dir = ROOT / "results" / "cpu-refit-gap-2026-11-30"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(output, indent=2) + "\n")
    (out_dir / "linear.json").write_text(json.dumps(linear.to_dict()) + "\n")
    (out_dir / "history_tree.json").write_text(json.dumps(tree.to_dict()) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
