"""Callable length choices. Part A runs the action this module returns.

Direct policies choose 48 or 64 before inference, using the previous accepted
chunk. Extend policies see the finished 48-frame pass and either accept it or
ask Part A to rerun 64 from the same saved state. The 0.5 confidence threshold
is an untuned placeholder.

``learned_direct`` is the version 0.3 scheduler. It reads the finished chunk's
confidence, loads a saved six-length model, and returns 32, 48, 64, 80, 96, or
128. It does not open ground truth. The first chunk of a video is fixed at 48
by the runner, before this function is called.

``confidence_six_direct`` is the untuned six-length baseline. Low confidence
picks a longer chunk. The five default cuts are placeholders. Validation
replaces them; this module does not look at a score to choose them.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from adaptive_point4d.contracts import (
    FEATURE_VERSION,
    POLICY_VERSION,
    SIX_WAY_LENGTHS,
    SIX_WAY_VERSION,
    ChunkResult,
    PolicyDecision,
    validate_decision,
)
from adaptive_point4d.features import extract_confidence_features
from adaptive_point4d.scheduler import choose_length, load_scheduler

POLICY_NAMES = (
    "fixed_48",
    "fixed_64",
    "random_direct",
    "random_extend",
    "confidence_direct",
    "confidence_extend",
    "confidence_six_direct",
    "learned_direct",
)

# Low confidence to high confidence. The first chunk is still fixed at 48.
CONFIDENCE_SIX_ORDER = (128, 96, 80, 64, 48, 32)
DEFAULT_CONFIDENCE_EDGES = (0.2, 0.4, 0.5, 0.6, 0.8)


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
    if policy_name == "confidence_six_direct":
        return _confidence_six_direct(
            sequence_id=sequence_id,
            state_id=state_id,
            availability=availability,
            result=result,
            config=config,
            threshold=threshold,
        )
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


def confidence_edges(config: dict) -> tuple[float, ...]:
    """Return five strictly increasing cuts. Missing cuts stay at the placeholder."""

    raw = config.get("confidence_edges", list(DEFAULT_CONFIDENCE_EDGES))
    if not isinstance(raw, (list, tuple)) or len(raw) != len(DEFAULT_CONFIDENCE_EDGES):
        raise ValueError("confidence_edges needs five cuts, one between each of the six lengths")
    edges = tuple(float(value) for value in raw)
    if any(not np.isfinite(edge) or not 0.0 <= edge <= 1.0 for edge in edges):
        raise ValueError("confidence_edges must be finite and inside [0, 1]")
    if any(right <= left for left, right in zip(edges, edges[1:])):
        raise ValueError("confidence_edges must be strictly increasing")
    return edges


def length_from_confidence(median: float, edges: tuple[float, ...]) -> int:
    """Map a finished chunk's confidence median onto the six-length menu."""

    if not np.isfinite(median):
        raise ValueError("confidence_six_direct needs a finite confidence median")
    for edge, length in zip(edges, CONFIDENCE_SIX_ORDER):
        if median < edge:
            return length
    return CONFIDENCE_SIX_ORDER[-1]


def _confidence_six_direct(
    *,
    sequence_id: str,
    state_id: str,
    availability: str,
    result: ChunkResult | None,
    config: dict,
    threshold: float | None,
) -> PolicyDecision:
    """Choose a longer chunk when the finished chunk is less confident."""

    if threshold is not None:
        raise ValueError(
            "confidence_six_direct reads confidence_edges from its config, not one threshold override"
        )
    if availability != "previous_accepted":
        raise ValueError("confidence_six_direct runs before inference")
    if result is None:
        raise ValueError("confidence_six_direct needs the chunk result it is allowed to inspect")
    edges = confidence_edges(config)
    features = extract_confidence_features(
        result,
        availability,
        low_threshold=float(config.get("low_confidence_threshold", 0.5)),
        lower_quantile=float(config.get("lower_quantile", 0.25)),
    )
    if features.missing or features.confidence_median is None:
        action = CONFIDENCE_SIX_ORDER[0]
    else:
        action = length_from_confidence(features.confidence_median, edges)
    if action not in SIX_WAY_LENGTHS:
        raise ValueError(f"confidence_six_direct returned {action}, outside {SIX_WAY_LENGTHS}")
    decision = PolicyDecision(
        policy_version=SIX_WAY_VERSION,
        policy_name="confidence_six_direct",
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
    row = {
        "confidence_median": features.confidence_median,
        "confidence_lower_quantile": features.confidence_lower_quantile,
        "low_confidence_fraction": features.low_confidence_fraction,
        "previous_chunks": list(previous_chunks or [])[-2:],
    }
    saved = load_scheduler(scheduler_path)
    action = choose_length(saved, row, config.get("model_name"))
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
