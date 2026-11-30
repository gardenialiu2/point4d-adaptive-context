"""Choose a chunk length from predicted error plus a declared cost.

Predicted error stays in meters. The cost is applied afterward. Three costs
are controls for the same error model:

- ``zero``: pick the lowest predicted error.
- ``memory``: add penalty times peak GiB. Lengths above the memory limit
  are dropped first. The limit is a feasibility check, not part of the sum.
- ``branch_runtime_s``: add penalty times candidate-plus-continuation seconds.
- ``candidate_runtime_s``: add penalty times the candidate chunk's own seconds.
- ``seconds_per_new_frame``: add penalty times candidate seconds / (length - 8).
- ``runtime_table``: add penalty times a length-only table fit on training rows.

The penalty grids below were written down before the saved-label ablation.
They are not a selected operating point. A full video rollout picks that.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from adaptive_point4d.scheduler import LENGTHS, SchedulerError, menu_columns

COST_CHOOSER_VERSION = "cost-chooser-v1"
MEMORY_PENALTY_GRID = (0.0, 0.001, 0.01, 0.05, 0.1)
RUNTIME_PENALTY_GRID = (0.0, 0.01, 0.05, 0.1, 0.5)
# Collection GPU. A length whose candidate peak exceeds this is infeasible.
MEMORY_LIMIT_GIB = 80.0
OVERLAP = 8
RUNTIME_KEYS = (
    "branch_runtime_s",
    "candidate_runtime_s",
    "seconds_per_new_frame",
    "runtime_table",
)


def new_frames(length: int) -> int:
    frames = int(length) - OVERLAP
    if frames <= 0:
        raise SchedulerError("a candidate must advance at least one new frame")
    return frames


def branch_runtime_s(row: dict[str, Any]) -> np.ndarray:
    """Candidate plus fixed-48 continuation, shared prefix excluded."""

    costs = row.get("branch_costs") or {}
    values = []
    for length in LENGTHS:
        item = costs.get(str(length), costs.get(length))
        if not isinstance(item, dict) or item.get("runtime_s") is None:
            raise SchedulerError(f"row is missing branch runtime for {length}")
        values.append(float(item["runtime_s"]))
    return _nonnegative(np.array(values, dtype=float), "branch runtime")


def candidate_runtime_s(row: dict[str, Any]) -> np.ndarray:
    """Seconds of the first pass of each branch, which is the candidate itself."""

    ledger = row.get("pass_ledger") or {}
    values = []
    for length in LENGTHS:
        passes = ledger.get(f"branch_{length}")
        if not passes:
            raise SchedulerError(f"row is missing the candidate pass for {length}")
        first = passes[0]
        if int(first.get("length", -1)) != length:
            raise SchedulerError(f"first pass of branch {length} is not that candidate")
        runtime = (first.get("costs") or {}).get("runtime_s")
        if runtime is None:
            raise SchedulerError(f"candidate {length} has no runtime")
        values.append(float(runtime))
    return _nonnegative(np.array(values, dtype=float), "candidate runtime")


def seconds_per_new_frame(row: dict[str, Any]) -> np.ndarray:
    return candidate_runtime_s(row) / np.array([new_frames(length) for length in LENGTHS], dtype=float)


def runtime_table_s(row: dict[str, Any]) -> np.ndarray:
    table = row.get("runtime_table_s") or {}
    values = []
    for length in LENGTHS:
        if str(length) not in table and length not in table:
            raise SchedulerError(f"runtime table is missing {length}")
        values.append(float(table[str(length)] if str(length) in table else table[length]))
    return _nonnegative(np.array(values, dtype=float), "runtime table")


def cost_vector(row: dict[str, Any], cost: str, memory_gib: np.ndarray | None = None) -> np.ndarray:
    if cost == "zero":
        return np.zeros(len(LENGTHS), dtype=float)
    if cost == "memory":
        if memory_gib is None:
            raise SchedulerError("memory cost needs a peak-GiB vector")
        return np.asarray(memory_gib, dtype=float)
    readers = {
        "branch_runtime_s": branch_runtime_s,
        "candidate_runtime_s": candidate_runtime_s,
        "seconds_per_new_frame": seconds_per_new_frame,
        "runtime_table": runtime_table_s,
    }
    if cost not in readers:
        raise SchedulerError(f"unknown cost {cost}")
    return readers[cost](row)


def train_runtime_table(rows: list[dict[str, Any]], key: str) -> dict[str, float]:
    """Mean measured cost of each length on training rows only."""

    if key not in {"branch_runtime_s", "candidate_runtime_s", "seconds_per_new_frame"}:
        raise SchedulerError(f"cannot average {key}")
    train = [row for row in rows if row.get("split") == "train"]
    if len(train) < 2:
        raise SchedulerError("a runtime table needs at least two training rows")
    stacked = np.vstack([cost_vector(row, key) for row in train])
    means = stacked.mean(axis=0)
    return {str(length): float(value) for length, value in zip(LENGTHS, means, strict=True)}


def choose_with_cost(
    predicted: np.ndarray,
    row: dict[str, Any],
    *,
    menu: Any | None = None,
    cost: str = "memory",
    penalty: float = 0.0,
    memory_gib: np.ndarray | None = None,
    memory_limit_gib: float | None = None,
) -> int:
    """Return one legal length. Infeasible lengths are not chosen."""

    columns = menu_columns(menu)
    predicted = np.asarray(predicted, dtype=float)
    if memory_gib is None:
        from adaptive_point4d.scheduler import memory_vector

        memory_gib = memory_vector(row.get("memory_gib"))
    memory_gib = np.asarray(memory_gib, dtype=float)
    costs = cost_vector(row, "zero" if cost == "zero" else cost, memory_gib)
    if cost == "zero":
        penalty = 0.0
    scores = predicted + float(penalty) * costs
    feasible = np.ones(len(LENGTHS), dtype=bool)
    if memory_limit_gib is not None:
        feasible = memory_gib <= float(memory_limit_gib) + 1e-9
    scores = np.where(feasible, scores, np.inf)
    usable = [column for column in columns if np.isfinite(scores[column])]
    if not usable:
        raise SchedulerError("no length fits the memory limit")
    best = min(usable, key=lambda column: (scores[column], LENGTHS[column]))
    return int(LENGTHS[best])


def _nonnegative(values: np.ndarray, name: str) -> np.ndarray:
    if not np.isfinite(values).all() or np.any(values < 0):
        raise SchedulerError(f"{name} must be finite and non-negative")
    return values
