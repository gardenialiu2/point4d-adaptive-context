"""Callable length choices. Part A runs the action this module returns.

Direct policies choose 48 or 64 before inference, using the previous accepted
chunk. Extend policies see the finished 48-frame pass and either accept it or
ask Part A to rerun 64 from the same saved state. The 0.5 confidence threshold
is an untuned placeholder.

``learned_direct`` is the version 0.3 scheduler. It reads the finished chunk's
confidence, loads a saved six-length model, and returns 32, 48, 64, 80, 96, or
128. It does not open ground truth. The first chunk of a video is fixed at 48
by the runner, before this function is called.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from adaptive_point4d.contracts import (
    FEATURE_VERSION,
    POLICY_VERSION,
    SIX_WAY_VERSION,
    ChunkResult,
    PolicyDecision,
    validate_decision,
)
from adaptive_point4d.feature_contract import FEATURE_CONTRACT_VERSION, extract_decision_row
from adaptive_point4d.features import extract_confidence_features, track_summaries
from adaptive_point4d.scheduler import choose_length, load_scheduler

POLICY_NAMES = (
    "fixed_48",
    "fixed_64",
    "random_direct",
    "random_extend",
    "confidence_direct",
    "confidence_extend",
    "learned_direct",
)


def load_policy_config(path: Path | str | None = None) -> dict:
    config_path = Path(path) if path is not None else _default_config_path()
    if not config_path.is_file():
        return {
            "low_confidence_threshold": 0.5,
            "lower_quantile": 0.25,
            "threshold_tuned": False,
        }
    return json.loads(config_path.read_text())


def decide(
    policy_name: str,
    *,
    sequence_id: str,
    state_id: str,
    availability: str,
    result: ChunkResult | None = None,
    threshold: float | None = None,
    seed: int = 0,
    config_path: Path | str | None = None,
    previous_chunks: list[dict] | None = None,
) -> PolicyDecision:
    """Return the next action. ``result`` is required for confidence policies."""

    if policy_name not in POLICY_NAMES:
        raise ValueError(f"unknown policy {policy_name}; expected one of {POLICY_NAMES}")
    config = load_policy_config(config_path)
    if policy_name == "learned_direct":
        return _learned_direct(
            sequence_id=sequence_id,
            state_id=state_id,
            availability=availability,
            result=result,
            config=config,
            previous_chunks=previous_chunks,
        )
    low_threshold = float(config["low_confidence_threshold"] if threshold is None else threshold)
    needs_result = policy_name in {"confidence_direct", "confidence_extend"}
    if needs_result and result is None:
        raise ValueError(f"{policy_name} needs the chunk result it is allowed to inspect")
    if policy_name in {"fixed_48", "fixed_64", "random_direct", "confidence_direct"}:
        mode = "direct"
        if availability != "previous_accepted":
            raise ValueError("direct policies run before inference")
    else:
        mode = "extend"
        if availability != "standard_pass":
            raise ValueError("extend policies run after the 48-frame pass")

    generator = np.random.default_rng(seed)
    if policy_name == "fixed_48":
        action: int | str = 48
        used_seed = None
    elif policy_name == "fixed_64":
        action = 64
        used_seed = None
    elif policy_name == "random_direct":
        action = int(generator.choice([48, 64]))
        used_seed = seed
    elif policy_name == "random_extend":
        action = str(generator.choice(["accept", "extend"]))
        used_seed = seed
    else:
        assert result is not None
        features = extract_confidence_features(
            result,
            availability,
            low_threshold=low_threshold,
            lower_quantile=float(config["lower_quantile"]),
        )
        choose_long = features.missing or (
            features.confidence_median is not None and features.confidence_median < low_threshold
        )
        action = (64 if choose_long else 48) if mode == "direct" else (
            "extend" if choose_long else "accept"
        )
        used_seed = None

    decision = PolicyDecision(
        policy_version=POLICY_VERSION,
        policy_name=policy_name,
        mode=mode,
        action=action,
        feature_version=FEATURE_VERSION,
        sequence_id=sequence_id,
        state_id=state_id,
        availability=availability,
        seed=used_seed,
    )
    validate_decision(decision)
    return decision


def _learned_direct(
    *,
    sequence_id: str,
    state_id: str,
    availability: str,
    result: ChunkResult | None,
    config: dict,
    previous_chunks: list[dict] | None,
) -> PolicyDecision:
    """Choose the next length from a saved scheduler and the finished chunk."""

    if availability != "previous_accepted":
        raise ValueError("learned_direct runs before inference")
    if result is None:
        raise ValueError("learned_direct needs the chunk result it is allowed to inspect")
    scheduler_path = config.get("scheduler_path")
    if not scheduler_path:
        raise ValueError("learned_direct config needs scheduler_path")
    features = extract_confidence_features(
        result,
        availability,
        low_threshold=float(config.get("low_confidence_threshold", 0.5)),
        lower_quantile=float(config.get("lower_quantile", 0.25)),
    )
    if features.missing or features.confidence_median is None:
        raise ValueError("learned_direct needs finite confidence on the finished chunk")
    earlier = list(previous_chunks or [])[-2:]
    partner = earlier[-1] if earlier else None
    previous = None
    if partner and partner.get("traj_tail") is not None and partner.get("frame_tail") is not None:
        previous = (partner["frame_tail"], partner["traj_tail"])
    saved = load_scheduler(scheduler_path)
    if config.get("feature_contract") == FEATURE_CONTRACT_VERSION:
        row = extract_decision_row(result, previous_tracks=previous, previous_chunks=earlier)
        if config.get("runtime_table_s") is not None:
            row["runtime_table_s"] = config["runtime_table_s"]
        if config.get("memory_gib") is not None:
            row["memory_gib"] = config["memory_gib"]
        action = choose_length(
            saved,
            row,
            config.get("model_name"),
            config.get("lengths"),
            cost=str(config.get("cost", "memory")),
            penalty=config.get("penalty"),
            memory_limit_gib=config.get("memory_limit_gib"),
            require_measured=True,
        )
    else:
        row = {
            "confidence_median": features.confidence_median,
            "confidence_lower_quantile": features.confidence_lower_quantile,
            "low_confidence_fraction": features.low_confidence_fraction,
            "previous_chunks": earlier,
        }
        row.update(track_summaries(result.trajectories_global, result.confidence, result.frame_ids, previous))
        action = choose_length(saved, row, config.get("model_name"), config.get("lengths"))
    decision = PolicyDecision(
        policy_version=SIX_WAY_VERSION,
        policy_name="learned_direct",
        mode="direct",
        action=action,
        feature_version=FEATURE_VERSION,
        sequence_id=sequence_id,
        state_id=state_id,
        availability=availability,
        seed=None,
    )
    validate_decision(decision)
    return decision


def _default_config_path() -> Path:
    return Path(__file__).resolve().parents[2] / "configs" / "policy_defaults.json"
