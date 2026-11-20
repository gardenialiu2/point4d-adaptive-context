"""Callable length choices. Part A runs the action this module returns.

Direct policies choose 48 or 64 before inference, using the previous accepted
chunk. Extend policies see the finished 48-frame pass and either accept it or
ask Part A to rerun 64 from the same saved state. The 0.5 confidence threshold
is an untuned placeholder.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from adaptive_point4d.contracts import (
    FEATURE_VERSION,
    POLICY_VERSION,
    ChunkResult,
    PolicyDecision,
    validate_decision,
)
from adaptive_point4d.features import extract_confidence_features

POLICY_NAMES = (
    "fixed_48",
    "fixed_64",
    "random_direct",
    "random_extend",
    "confidence_direct",
    "confidence_extend",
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
) -> PolicyDecision:
    """Return the next action. ``result`` is required for confidence policies."""

    if policy_name not in POLICY_NAMES:
        raise ValueError(f"unknown policy {policy_name}; expected one of {POLICY_NAMES}")
    config = load_policy_config(config_path)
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


def _default_config_path() -> Path:
    return Path(__file__).resolve().parents[2] / "configs" / "policy_defaults.json"
