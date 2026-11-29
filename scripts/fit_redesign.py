#!/usr/bin/env python3
"""Refit the four schedulers on the saved labels and compare declared costs.

This is the CPU part of Vivian's redesign work. It does not run Point4D, does
not open test videos, and does not pick a rollout winner. The one-step
numbers are diagnostics. Gardenia's full-video runs still decide the setting.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adaptive_point4d.cost_chooser import (  # noqa: E402
    COST_CHOOSER_VERSION,
    MEMORY_LIMIT_GIB,
    MEMORY_PENALTY_GRID,
    RUNTIME_PENALTY_GRID,
    choose_with_cost,
    train_runtime_table,
)
from adaptive_point4d.feature_contract import (  # noqa: E402
    FEATURE_CONTRACT_VERSION,
    FEATURE_UNITS,
    validate_table,
)
from adaptive_point4d.occlusion_contract import (  # noqa: E402
    DURATION_BINS,
    OCCLUSION_CONTRACT_VERSION,
    REAPPEARANCE_WINDOW,
)
from adaptive_point4d.scheduler import (  # noqa: E402
    CURRENT_FEATURES,
    LENGTHS,
    feature_matrix,
    load_model,
    train_payload,
)
from adaptive_point4d.scoring_targets import SCORING_TARGET_VERSION, scoring_windows  # noqa: E402

MODEL_NAMES = ("linear", "mlp", "history_mlp", "history_tree")
SOURCE_FILES = (
    "src/adaptive_point4d/scoring_targets.py",
    "src/adaptive_point4d/feature_contract.py",
    "src/adaptive_point4d/cost_chooser.py",
    "src/adaptive_point4d/occlusion_contract.py",
    "src/adaptive_point4d/scheduler.py",
    "src/adaptive_point4d/metrics.py",
    "scripts/fit_redesign.py",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "vivian-redesign-2026-11-29")
    parser.add_argument("--exclude-sequence", action="append", default=[])
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    old_payload = json.loads((ROOT / "results/v1v2-2026-11-29/old_target_rows.json").read_text())
    new_payload = json.loads((ROOT / "results/v1v2-2026-11-29/new_target_rows.json").read_text())
    audit = json.loads((ROOT / "results/v1v2-2026-11-29/score_audit.json").read_text())
    old_rows = old_payload["rows"]
    new_rows = new_payload["rows"]
    _same_cohort(old_rows, new_rows)
    excluded_ids = set(args.exclude_sequence)
    if excluded_ids:
        old_rows, dropped = _drop_sequences(old_rows, excluded_ids)
        new_rows, _ = _drop_sequences(new_rows, excluded_ids)
    else:
        dropped = []
    validate_table(old_rows)
    validate_table(new_rows)
    window_mismatches = _check_windows(new_rows, audit)
    if window_mismatches:
        raise SystemExit(f"{len(window_mismatches)} scoring windows do not match the frozen contract")

    fits = {}
    for name, rows in (("delayed", old_rows), ("all_new", new_rows)):
        trained = train_payload(
            {"measured": True, "rows": rows},
            penalty=0.0,
            allow_constant_label=True,
            seed=0,
        )
        fits[name] = trained["previous_accepted"]
        (output / f"{name}_scheduler.json").write_text(json.dumps(fits[name]) + "\n")

    tables = {
        key: train_runtime_table(new_rows, key)
        for key in ("branch_runtime_s", "candidate_runtime_s", "seconds_per_new_frame")
    }
    validation = [row for row in new_rows if row["split"] == "val"]
    training = [row for row in new_rows if row["split"] == "train"]
    predictions = {
        name: _predict(fits["all_new"], name, validation) for name in MODEL_NAMES
    }
    cost_ablation = _cost_ablation(validation, predictions, tables)
    target_ablation = {
        "delayed": _target_summary(fits["delayed"], old_rows),
        "all_new": _target_summary(fits["all_new"], new_rows),
    }
    menu = _rollout_menu(tables["branch_runtime_s"], output)
    scale_audit = _scale_audit(training)
    mixed_path = ROOT / "data" / "scheduler" / "mixed_history_rows.json"
    receipt = {
        "scoring_target_version": SCORING_TARGET_VERSION,
        "feature_contract": FEATURE_CONTRACT_VERSION,
        "feature_units": FEATURE_UNITS,
        "cost_chooser_version": COST_CHOOSER_VERSION,
        "occlusion_contract": OCCLUSION_CONTRACT_VERSION,
        "occlusion_duration_bins": list(DURATION_BINS),
        "reappearance_window_frames": REAPPEARANCE_WINDOW,
        "cohort": {
            "name": "train_without_" + "_".join(sorted(excluded_ids)) if excluded_ids else "train_original98_plus_validation20",
            "train_rows": len(training),
            "validation_rows": len(validation),
            "validation_videos": sorted({row["sequence_id"] for row in validation}),
            "excluded_sequences": sorted(excluded_ids),
            "dropped_rows": dropped,
            "also_excluded_earlier": "ani18_new_f boundaries 15 and 17, missing six-feature history",
            "paired": True,
        },
        "window_mismatches": window_mismatches,
        "scale_audit": scale_audit,
        "target_ablation": target_ablation,
        "runtime_tables_train_only": tables,
        "memory_limit_gib": MEMORY_LIMIT_GIB,
        "memory_penalty_grid_m_per_gib": list(MEMORY_PENALTY_GRID),
        "runtime_penalty_grid_m_per_second": list(RUNTIME_PENALTY_GRID),
        "cost_ablation_one_step": cost_ablation,
        "history_ablation": {
            "status": "blocked",
            "reason": "mixed-length training histories are not in the saved data",
            "expected_file": str(mixed_path),
            "present": mixed_path.is_file(),
        },
        "selection": {
            "selected_config": None,
            "reason": (
                "One-step validation error does not choose the policy. "
                "The winner is the lowest full-video validation EPE at or below "
                "1.0 times fixed-48 runtime, after Gardenia runs the menu."
            ),
        },
        "rollout_menu_count": len(menu),
        "hashes_sha256": {
            path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in SOURCE_FILES
        },
    }
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    (output / "rollout_menu.json").write_text(json.dumps(menu, indent=2) + "\n")
    if not excluded_ids:
        config_dir = ROOT / "configs" / "redesign"
        config_dir.mkdir(parents=True, exist_ok=True)
        (config_dir / "rollout_menu.json").write_text(json.dumps(menu, indent=2) + "\n")
        (config_dir / "runtime_table.json").write_text(
            json.dumps({"split": "train", "branch_runtime_s": tables["branch_runtime_s"]}, indent=2) + "\n"
        )
    print(json.dumps({
        "output": str(output),
        "train_rows": len(training),
        "validation_rows": len(validation),
        "menu": len(menu),
        "history_ablation": "blocked",
        "selection": None,
    }, indent=2))
    return 0


def _drop_sequences(rows: list[dict], sequence_ids: set[str]) -> tuple[list[dict], list[dict]]:
    kept, dropped = [], []
    for row in rows:
        if row["sequence_id"] in sequence_ids:
            dropped.append({
                "sequence_id": row["sequence_id"],
                "boundary_index": row["boundary_index"],
                "split": row["split"],
            })
        else:
            kept.append(row)
    if not dropped:
        raise SystemExit(f"no rows matched {sorted(sequence_ids)}")
    if sum(row["split"] == "train" for row in kept) < 2:
        raise SystemExit("excluding those sequences left fewer than two training rows")
    return kept, dropped


def _same_cohort(old_rows: list[dict], new_rows: list[dict]) -> None:
    if len(old_rows) != len(new_rows):
        raise SystemExit("old and new target tables have different row counts")
    for index, (old, new) in enumerate(zip(old_rows, new_rows, strict=True)):
        if (old["sequence_id"], old["boundary_index"], old["split"]) != (
            new["sequence_id"],
            new["boundary_index"],
            new["split"],
        ):
            raise SystemExit(f"row {index} does not match across the two targets")
        for name in CURRENT_FEATURES:
            if old[name] != new[name]:
                raise SystemExit(f"row {index} features differ across targets")


def _check_windows(rows: list[dict], audit: list[dict]) -> list[dict]:
    index = {(row["sequence_id"], row["boundary_index"]): row for row in audit}
    mismatches = []
    for row in rows:
        key = (row["sequence_id"], row["boundary_index"])
        saved = index.get(key)
        if saved is None:
            mismatches.append({"sequence_id": key[0], "boundary_index": key[1], "reason": "missing audit"})
            continue
        targets = saved["targets"]
        new = targets["new_scoring_interval_inclusive"]
        old = targets["old_scoring_interval_inclusive"]
        windows = scoring_windows(int(row["incoming_completed_through_frame"]), int(new[1]))
        if [windows["all_new"]["start"], windows["all_new"]["end"]] != list(new):
            mismatches.append({"sequence_id": key[0], "boundary_index": key[1], "reason": "all-new window"})
        if [windows["delayed"]["start"], windows["delayed"]["end"]] != list(old):
            mismatches.append({"sequence_id": key[0], "boundary_index": key[1], "reason": "delayed window"})
    return mismatches


def _predict(saved: dict, model_name: str, rows: list[dict]) -> np.ndarray:
    raw = saved["models"][model_name]
    model = load_model(raw)
    return model.predict(feature_matrix(rows, bool(raw["history"])))


def _target_summary(saved: dict, rows: list[dict]) -> dict[str, Any]:
    validation = [row for row in rows if row["split"] == "val"]
    return {
        "evidence_gate": saved["evidence_gate"],
        "validation_mse": saved["validation_mse"],
        "train_mse": saved["train_mse"],
        "lowest_validation_mse_model": saved["selected_model"],
        "fixed_48_mean_epe_m": _mean_length_epe(validation, 48),
        "oracle_mean_epe_m": _oracle(validation),
        "note": "lowest_validation_mse_model predicts the six errors. It is not a deployed winner.",
    }


def _cost_ablation(rows: list[dict], predictions: dict[str, np.ndarray], tables: dict[str, dict]) -> dict:
    specs = [("zero", "zero", 0.0, None)]
    specs.extend(("memory", "memory", penalty, None) for penalty in MEMORY_PENALTY_GRID if penalty > 0)
    for key in ("branch_runtime_s", "seconds_per_new_frame"):
        specs.extend((key, "runtime_table", penalty, tables[key]) for penalty in RUNTIME_PENALTY_GRID if penalty > 0)
    report = {}
    for model_name, predicted in predictions.items():
        entries = []
        for name, cost, penalty, table in specs:
            chosen, errors = [], []
            for row, scores in zip(rows, predicted, strict=True):
                scored = dict(row)
                if table is not None:
                    scored["runtime_table_s"] = table
                length = choose_with_cost(
                    scores,
                    scored,
                    cost=cost,
                    penalty=penalty,
                    memory_limit_gib=MEMORY_LIMIT_GIB,
                )
                chosen.append(length)
                errors.append(float(row[f"error_{length}"]))
            entries.append({
                "cost": name,
                "penalty": penalty,
                "one_step_mean_epe_m": float(np.mean(errors)),
                "per_video_mean_epe_m": _per_video(rows, errors),
                "length_counts": {str(length): int(count) for length, count in sorted(Counter(chosen).items())},
            })
        report[model_name] = entries
    return report


def _rollout_menu(branch_table: dict[str, float], output: Path) -> list[dict]:
    menu = []
    for model_name in MODEL_NAMES:
        menu.append(_config(model_name, "zero", 0.0, None, output))
        for penalty in MEMORY_PENALTY_GRID:
            if penalty == 0:
                continue
            menu.append(_config(model_name, "memory", penalty, None, output))
        for penalty in RUNTIME_PENALTY_GRID:
            if penalty == 0:
                continue
            menu.append(_config(model_name, "runtime_table", penalty, branch_table, output))
    return menu


def _config(model_name: str, cost: str, penalty: float, table: dict | None, output: Path) -> dict:
    unit = "meters per GiB" if cost == "memory" else "meters per second"
    if cost == "zero":
        unit = "none"
    return {
        "feature_contract": FEATURE_CONTRACT_VERSION,
        "scoring_target": "all_new",
        "scheduler_file": str(output / "all_new_scheduler.json"),
        "model_name": model_name,
        "cost": cost,
        "penalty": penalty,
        "penalty_unit": unit,
        "runtime_table_s": table,
        "runtime_table_meaning": "train-only mean candidate-plus-continuation seconds" if table else None,
        "memory_limit_gib": MEMORY_LIMIT_GIB,
        "selected": False,
    }


def _mean_length_epe(rows: list[dict], length: int) -> float:
    return float(np.mean([row[f"error_{length}"] for row in rows]))


def _oracle(rows: list[dict]) -> float:
    values = []
    for row in rows:
        values.append(min(float(row[f"error_{length}"]) for length in LENGTHS))
    return float(np.mean(values))


def _per_video(rows: list[dict], errors: list[float]) -> dict[str, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row, error in zip(rows, errors, strict=True):
        grouped[row["sequence_id"]].append(error)
    return {name: float(np.mean(values)) for name, values in sorted(grouped.items())}


def _scale_audit(rows: list[dict]) -> list[dict]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        grouped[row["sequence_id"]].append(float(np.mean([row[f"error_{length}"] for length in LENGTHS])))
    report = []
    for name, values in sorted(grouped.items(), key=lambda item: -float(np.mean(item[1]))):
        report.append({
            "sequence_id": name,
            "n_rows": len(values),
            "mean_candidate_epe_m": float(np.mean(values)),
        })
    return report


if __name__ == "__main__":
    raise SystemExit(main())
