"""Score finished full-video rollouts. This does not train or choose a policy.

Each completed run is one policy on one video. The reference runtime is
``fixed_48`` on the same videos. A hindsight block, when the label rows are
supplied, is the minimum of the six one-step branch errors. It is not a
rollout and it is not ``learned_direct``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from adaptive_point4d.contracts import ChunkResult, GroundTruth, load_json
from adaptive_point4d.metrics import score_chunk_result
from adaptive_point4d.scheduler import LENGTHS

GIB = 1024.0 ** 3
STATUSES = ("completed", "failed", "oom")


def score_rollouts(index: dict[str, Any], root: Path) -> dict[str, Any]:
    """Aggregate an index of rollout files into one comparison."""

    split = index.get("split")
    if split not in {"train", "val", "test"}:
        raise ValueError("index split must be train, val, or test")
    reference = str(index.get("reference_policy") or "fixed_48")
    rollouts = index.get("rollouts")
    if not isinstance(rollouts, list) or not rollouts:
        raise ValueError("index needs at least one rollout")
    grouped: dict[tuple[str, str, int], dict[str, Any]] = {}
    for entry in rollouts:
        parsed = _entry(entry, split, root)
        key = (parsed["policy"], parsed["sequence_id"], parsed["repeat_id"])
        if key in grouped:
            raise ValueError(f"duplicate rollout for {key}")
        grouped[key] = parsed
    policies: dict[str, dict[str, Any]] = {}
    for (policy, sequence, _repeat), entry in grouped.items():
        video = policies.setdefault(policy, {}).setdefault(sequence, _blank_video())
        _add_repeat(video, entry)
    summarized = {
        policy: _summarize_policy(policy, videos, policies.get(reference, {}), reference)
        for policy, videos in policies.items()
    }
    return {
        "kind": "rollout_score_summary",
        "selects_policy": False,
        "used_for_selection": False,
        "split": split,
        "reference_policy": reference,
        "note": (
            "Scores finished rollouts only. It does not train a scheduler, "
            "choose lambda, or fill a missing learned-policy result."
        ),
        "policies": summarized,
        "plot_points": _plot_points(summarized),
        "hindsight_one_step": _hindsight(index.get("hindsight_rows")),
    }


def write_error_runtime_plot(summary: dict[str, Any], path: Path) -> None:
    """Write an SVG of mean error against total median runtime."""

    points = [point for point in summary.get("plot_points", []) if point["mean_epe_m"] is not None]
    if not points:
        raise ValueError("the summary has no completed policy to plot")
    width, height, left, right, top, bottom = 640, 420, 70, 20, 20, 50
    xs = [float(point["total_median_runtime_s"]) for point in points]
    ys = [float(point["mean_epe_m"]) for point in points]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    if xmax == xmin:
        xmax = xmin + 1.0
    if ymax == ymin:
        ymax = ymin + 1.0
    pad_x = 0.08 * (xmax - xmin)
    pad_y = 0.12 * (ymax - ymin)
    xmin, xmax = xmin - pad_x, xmax + pad_x
    ymin, ymax = ymin - pad_y, ymax + pad_y

    def sx(value: float) -> float:
        return left + (value - xmin) / (xmax - xmin) * (width - left - right)

    def sy(value: float) -> float:
        return top + (ymax - value) / (ymax - ymin) * (height - top - bottom)

    labels = [
        (
            f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="5" fill="#1f4b99"/>'
            f'<text x="{sx(x) + 8:.1f}" y="{sy(y) - 8:.1f}" font-size="13" '
            f'font-family="sans-serif">{_xml(point["policy"])}</text>'
        )
        for point, x, y in zip(points, xs, ys)
    ]
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <rect width="100%" height="100%" fill="white"/>
  <line x1="{left}" y1="{sy(ymin):.1f}" x2="{sx(xmax):.1f}" y2="{sy(ymin):.1f}" stroke="#222"/>
  <line x1="{left}" y1="{sy(ymin):.1f}" x2="{left}" y2="{sy(ymax):.1f}" stroke="#222"/>
  <text x="{width / 2:.0f}" y="{height - 12}" text-anchor="middle" font-size="13" font-family="sans-serif">Total median runtime (s)</text>
  <text x="18" y="{height / 2:.0f}" transform="rotate(-90 18 {height / 2:.0f})" font-size="13" font-family="sans-serif">Mean EPE (m)</text>
  {''.join(labels)}
</svg>
'''
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(svg)


def _entry(entry: dict[str, Any], split: str, root: Path) -> dict[str, Any]:
    policy = _text(entry.get("policy"), "policy")
    sequence = _text(entry.get("sequence_id"), "sequence_id")
    if entry.get("split") != split:
        raise ValueError(f"{policy} on {sequence} is not in the {split} split")
    status = entry.get("status")
    if status not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}")
    repeat = entry.get("repeat_id", 0)
    if type(repeat) is not int or repeat < 0:
        raise ValueError("repeat_id must be a nonnegative integer")
    parsed = {"policy": policy, "sequence_id": sequence, "status": status, "repeat_id": repeat}
    if status != "completed":
        return parsed
    result_path = _path(root, entry.get("chunk_result"), "chunk_result")
    truth_path = _path(root, entry.get("ground_truth"), "ground_truth")
    result = ChunkResult.from_dict(load_json(result_path))
    truth = GroundTruth.from_dict(load_json(truth_path))
    if result.sequence_id != sequence or truth.sequence_id != sequence:
        raise ValueError(f"{policy} files do not match sequence {sequence}")
    score = score_chunk_result(result, truth)
    runtime, allocated, reserved = _costs(entry, result, root)
    parsed.update(
        score=score,
        runtime_s=runtime,
        peak_allocated_bytes=allocated,
        peak_reserved_bytes=reserved,
    )
    return parsed


def _costs(entry: dict[str, Any], result: ChunkResult, root: Path) -> tuple[float | None, int | None, int | None]:
    run_path = entry.get("run")
    costs = {}
    if run_path:
        payload = load_json(_path(root, run_path, "run"))
        costs = payload.get("costs") if isinstance(payload.get("costs"), dict) else {}
    runtime = costs.get("runtime_s", result.costs.runtime_s)
    allocated = costs.get("peak_cuda_allocated_bytes")
    reserved = costs.get("peak_cuda_reserved_bytes")
    if allocated is None and result.costs.peak_memory_mb is not None:
        allocated = int(round(result.costs.peak_memory_mb * 2**20))
    return (
        None if runtime is None else float(runtime),
        None if allocated is None else int(allocated),
        None if reserved is None else int(reserved),
    )


def _blank_video() -> dict[str, Any]:
    return {"repeats": [], "failures": []}


def _add_repeat(video: dict[str, Any], entry: dict[str, Any]) -> None:
    if entry["status"] != "completed":
        video["failures"].append({"repeat_id": entry["repeat_id"], "status": entry["status"]})
        return
    score = entry["score"]
    video["repeats"].append({
        "repeat_id": entry["repeat_id"],
        "epe_m": score.epe,
        "apd_percent": score.apd_percent,
        "survival": score.survival,
        "post_reappearance_epe": score.post_reappearance_epe,
        "runtime_s": entry["runtime_s"],
        "peak_allocated_bytes": entry["peak_allocated_bytes"],
        "peak_reserved_bytes": entry["peak_reserved_bytes"],
    })


def _summarize_policy(
    policy: str,
    videos: dict[str, dict[str, Any]],
    reference_videos: dict[str, dict[str, Any]],
    reference_policy: str,
) -> dict[str, Any]:
    rendered = {}
    failures = 0
    for sequence, video in sorted(videos.items()):
        failures += len(video["failures"])
        rendered[sequence] = _summarize_video(video, reference_videos.get(sequence))
    usable = [item for item in rendered.values() if item["mean_epe_m"] is not None]
    shared = [
        sequence for sequence, item in rendered.items()
        if item["median_runtime_s"] is not None
        and sequence in reference_videos
        and _median(_numbers(reference_videos[sequence], "runtime_s")) is not None
    ]
    total = _sum(item["median_runtime_s"] for item in rendered.values())
    reference_total = _sum(_median(_numbers(reference_videos[sequence], "runtime_s")) for sequence in shared)
    own_shared = _sum(rendered[sequence]["median_runtime_s"] for sequence in shared)
    ratio = None if reference_total in (None, 0) or own_shared is None else own_shared / reference_total
    return {
        "policy": policy,
        "videos": rendered,
        "mean_epe_m": _mean(item["mean_epe_m"] for item in usable),
        "apd_percent": _mean_dicts(item["apd_percent"] for item in usable),
        "survival": _mean_dicts(item["survival"] for item in usable),
        "post_reappearance_epe": _mean(
            item["post_reappearance_epe"] for item in usable if item["post_reappearance_epe"] is not None
        ),
        "total_median_runtime_s": total,
        "runtime_ratio_vs_fixed_48": ratio if reference_policy == "fixed_48" else None,
        "runtime_ratio_vs_reference": ratio,
        "max_peak_allocated_gib": _max_gib(item["max_peak_allocated_bytes"] for item in rendered.values()),
        "max_peak_reserved_gib": _max_gib(item["max_peak_reserved_bytes"] for item in rendered.values()),
        "failure_count": failures,
        "n_videos_scored": len(usable),
    }


def _summarize_video(video: dict[str, Any], reference: dict[str, Any] | None) -> dict[str, Any]:
    repeats = video["repeats"]
    reference_runtime = None if reference is None else _median(_numbers(reference, "runtime_s"))
    runtime = _median(item["runtime_s"] for item in repeats)
    return {
        "n_completed": len(repeats),
        "n_failed": sum(item["status"] == "failed" for item in video["failures"]),
        "n_oom": sum(item["status"] == "oom" for item in video["failures"]),
        "mean_epe_m": _mean(item["epe_m"] for item in repeats),
        "apd_percent": _mean_dicts(item["apd_percent"] for item in repeats),
        "survival": _mean_dicts(item["survival"] for item in repeats),
        "post_reappearance_epe": _mean(
            item["post_reappearance_epe"] for item in repeats if item["post_reappearance_epe"] is not None
        ),
        "median_runtime_s": runtime,
        "runtime_ratio_vs_reference": None if runtime is None or not reference_runtime else runtime / reference_runtime,
        "max_peak_allocated_bytes": _max_int(item["peak_allocated_bytes"] for item in repeats),
        "max_peak_reserved_bytes": _max_int(item["peak_reserved_bytes"] for item in repeats),
        "max_peak_allocated_gib": _gib(_max_int(item["peak_allocated_bytes"] for item in repeats)),
        "max_peak_reserved_gib": _gib(_max_int(item["peak_reserved_bytes"] for item in repeats)),
    }


def _hindsight(rows: Any) -> dict[str, Any] | None:
    if rows is None:
        return None
    if not isinstance(rows, list):
        raise ValueError("hindsight_rows must be a list of label rows")
    per_sequence: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        errors = {}
        for length in LENGTHS:
            value = row.get(f"error_{length}")
            if value is None or not _finite(value):
                raise ValueError(f"hindsight row is missing a finite error_{length}")
            errors[length] = float(value)
        best = min(errors, key=errors.get)
        per_sequence.setdefault(_text(row.get("sequence_id"), "sequence_id"), []).append({
            "best_length": int(best),
            "best_error_m": errors[best],
        })
    sequences = {
        sequence: {
            "n_boundaries": len(items),
            "mean_best_error_m": _mean(item["best_error_m"] for item in items),
            "length_counts": {
                str(length): sum(item["best_length"] == length for item in items) for length in LENGTHS
            },
        }
        for sequence, items in sorted(per_sequence.items())
    }
    return {
        "diagnostic_only": True,
        "not_a_rollout": True,
        "excluded_from_selection": True,
        "note": (
            "Minimum of the six one-step branch labels at each boundary. "
            "This is not a full-video schedule and it is not learned_direct."
        ),
        "sequences": sequences,
        "mean_best_error_m": _mean(item["mean_best_error_m"] for item in sequences.values()),
    }


def _plot_points(policies: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    points = []
    for policy, summary in sorted(policies.items()):
        if summary["mean_epe_m"] is None or summary["total_median_runtime_s"] is None:
            continue
        points.append({
            "policy": policy,
            "mean_epe_m": summary["mean_epe_m"],
            "total_median_runtime_s": summary["total_median_runtime_s"],
            "runtime_ratio_vs_reference": summary["runtime_ratio_vs_reference"],
        })
    return points


def _numbers(video: dict[str, Any], key: str) -> list[float]:
    return [item[key] for item in video["repeats"] if item[key] is not None]


def _mean(values) -> float | None:
    finite = [float(value) for value in values if value is not None and _finite(value)]
    if not finite:
        return None
    return sum(finite) / len(finite)


def _median(values) -> float | None:
    finite = sorted(float(value) for value in values if value is not None and _finite(value))
    if not finite:
        return None
    middle = len(finite) // 2
    if len(finite) % 2:
        return finite[middle]
    return (finite[middle - 1] + finite[middle]) / 2


def _sum(values) -> float | None:
    finite = [float(value) for value in values if value is not None and _finite(value)]
    if not finite:
        return None
    return sum(finite)


def _mean_dicts(rows) -> dict[str, float | None]:
    rows = [row for row in rows if isinstance(row, dict)]
    keys = sorted({key for row in rows for key in row})
    return {key: _mean(row.get(key) for row in rows) for key in keys}


def _max_int(values) -> int | None:
    finite = [int(value) for value in values if type(value) is int and value >= 0]
    return max(finite) if finite else None


def _gib(value: int | None) -> float | None:
    return None if value is None else value / GIB


def _max_gib(values) -> float | None:
    return _gib(_max_int(values))


def _finite(value: Any) -> bool:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return False
    return number == number and number not in {float("inf"), float("-inf")}


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _path(root: Path, value: Any, name: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"completed rollout needs {name}")
    path = Path(value)
    if not path.is_absolute():
        path = root / path
    if not path.is_file():
        raise ValueError(f"missing {name}: {path}")
    return path


def _xml(value: str) -> str:
    return value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def save_summary(summary: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n")
