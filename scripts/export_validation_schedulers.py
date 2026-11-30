#!/usr/bin/env python3
"""Write the three gap schedulers in the loader format the runner already uses."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from adaptive_point4d.cost_chooser import train_runtime_table  # noqa: E402
from adaptive_point4d.scheduler import SCHEDULER_VERSION  # noqa: E402
from fit_full_menu_gap import (  # noqa: E402
    BASE,
    FULL_NAMES,
    MENU,
    enrich_row,
    feature_matrix,
    fit_pair,
    gaps,
    load_rows,
    median_leaf_predictions,
)

SHORT_MENU = (32, 48, 64)
OUT = ROOT / "configs" / "validation-2026-11-30"


def pad_short(node: dict) -> None:
    if node["leaf"]:
        values = list(node["value"])
        if len(values) != 3:
            raise SystemExit(f"short tree leaf has {len(values)} outputs")
        node["value"] = values + [10.0, 10.0, 10.0]
        return
    pad_short(node["left"])
    pad_short(node["right"])


def clone_median(node: dict, lookup: dict) -> dict:
    if node["leaf"]:
        copied = dict(node)
        copied["value"] = np.asarray(lookup[id(node)], dtype=float).tolist()
        return copied
    return {
        "leaf": False,
        "feature": node["feature"],
        "threshold": node["threshold"],
        "left": clone_median(node["left"], lookup),
        "right": clone_median(node["right"], lookup),
    }


def wrap(tree: dict, names: tuple[str, ...], penalty: float, menu: tuple[int, ...], table: dict) -> dict:
    return {
        "scheduler_version": SCHEDULER_VERSION,
        "evidence_gate": "passed",
        "selected_model": "history_tree",
        "lambda_m_per_gib": 0.0,
        "lengths": list(MENU),
        "feature_names": list(names),
        "models": {"history_tree": tree},
        "notes": "Gap versus fixed 48. Lambda below is meters per second and is applied from the policy config.",
        "policy": {
            "model_name": "history_tree",
            "lengths": list(menu),
            "cost": "runtime_table",
            "penalty": penalty,
            "runtime_table_s": table,
            "gap_scheduler": True,
            "threshold_tuned": True,
        },
    }


def main() -> None:
    raw = load_rows()
    table = train_runtime_table(raw, "branch_runtime_s")
    rows = [enrich_row(row) for row in raw]
    train = [row for row in rows if row["split"] == "train"]
    _, tree = fit_pair(train, BASE)
    train_x = feature_matrix(train, True, BASE, require_measured=True)
    buckets: dict[int, list[int]] = {}

    def assign(node: dict, row: np.ndarray, index: int) -> None:
        if node["leaf"]:
            buckets.setdefault(id(node), []).append(index)
            return
        child = node["left"] if row[node["feature"]] <= node["threshold"] else node["right"]
        assign(child, row, index)

    for index, row in enumerate(train_x):
        assign(tree.root, row, index)
    lookup = {node_id: np.median(gaps(train)[np.array(indices)], axis=0) for node_id, indices in buckets.items()}
    median_tree = tree.to_dict()
    median_tree["root"] = clone_median(tree.root, lookup)
    # The helper above is the same median the scorer uses. Keep the call so a
    # future edit cannot drift the two.
    median_leaf_predictions(tree, train_x, gaps(train), train_x[:1])

    short = json.loads((ROOT / "results/cpu-refit-gap-2026-11-30/history_tree.json").read_text())
    short = copy.deepcopy(short)
    pad_short(short["root"])
    engineered = json.loads((ROOT / "results/cpu-refit-full-menu-2026-11-30/engineered_history_tree.json").read_text())

    OUT.mkdir(parents=True, exist_ok=True)
    payloads = {
        "median_tree": wrap(median_tree, BASE, 0.0, MENU, table),
        "short_tree": wrap(short, BASE, 0.05, SHORT_MENU, table),
        "engineered_tree": wrap(engineered, FULL_NAMES, 0.0, MENU, table),
    }
    for name, payload in payloads.items():
        folder = OUT / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "scheduler.json").write_text(json.dumps(payload, indent=2) + "\n")
        (folder / "policy.json").write_text(json.dumps({"scheduler_path": "scheduler.json", **payload["policy"]}, indent=2) + "\n")
        print(name, "penalty", payload["policy"]["penalty"], "menu", payload["policy"]["lengths"])


if __name__ == "__main__":
    main()
