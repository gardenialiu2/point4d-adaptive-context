"""The six-length confidence rule is a baseline, not a trained scheduler."""

import numpy as np
import pytest

from adaptive_point4d.contracts import (
    SIX_WAY_LENGTHS,
    ChunkResult,
    ChunkWindow,
    CostRecord,
    QuerySpec,
    SequenceManifest,
)
from adaptive_point4d.policies import (
    CONFIDENCE_SIX_ORDER,
    DEFAULT_CONFIDENCE_EDGES,
    decide,
    length_from_confidence,
)
from adaptive_point4d.runner import policy_contract, run_policy_session


def _chunk(value: float) -> ChunkResult:
    return ChunkResult(
        result_version="0.3",
        sequence_id="unit",
        state_id="finished",
        config_id="unit",
        length=4,
        overlap=8,
        candidate_start=0,
        candidate_end=3,
        terminal=True,
        frame_ids=[0, 1, 2, 3],
        query_ids=["p0", "p1"],
        trajectories_global=np.zeros((4, 2, 3)),
        confidence=np.full((4, 2), value, dtype=float),
        windows=[ChunkWindow(0, 3, 4, "candidate", True)],
        costs=CostRecord(None, None, None, 1, False, "constructed"),
        coordinate_frame="frame0_camera",
        input_state_id="incoming",
    )


def _choose(value: float, **kwargs) -> int:
    decision = decide(
        "confidence_six_direct",
        sequence_id="unit",
        state_id="finished",
        availability="previous_accepted",
        result=_chunk(value),
        **kwargs,
    )
    return int(decision.action)


def test_placeholder_edges_cover_every_length():
    assert length_from_confidence(0.0, DEFAULT_CONFIDENCE_EDGES) == 128
    assert _choose(0.19) == 128
    assert _choose(0.2) == 96
    assert _choose(0.4) == 80
    assert _choose(0.5) == 64
    assert _choose(0.6) == 48
    assert _choose(0.8) == 32
    assert _choose(1.0) == 32
    assert set(CONFIDENCE_SIX_ORDER) == set(SIX_WAY_LENGTHS)


def test_old_confidence_rule_stays_two_way():
    low = decide(
        "confidence_direct",
        sequence_id="unit",
        state_id="finished",
        availability="previous_accepted",
        result=_chunk(0.2),
    )
    high = decide(
        "confidence_direct",
        sequence_id="unit",
        state_id="finished",
        availability="previous_accepted",
        result=_chunk(0.9),
    )
    assert low.action == 64
    assert high.action == 48


def test_six_way_rule_rejects_a_single_threshold_override_and_a_short_menu():
    with pytest.raises(ValueError, match="confidence_edges"):
        _choose(0.1, threshold=0.5)
    with pytest.raises(ValueError, match="manifest_version=0.3"):
        policy_contract("confidence_six_direct", SequenceManifest(
            "0.2", "unit", "family", "val", "short_occlusion", "synthetic_fixture",
            list(range(48)), 1, 4, 6,
            [QuerySpec("p0", (1.0, 1.0), "object")],
            "/must/not/read/annotations.json", "frame0_camera", 8, [32, 48, 64],
        ))


def test_confidence_rule_changes_windows_on_the_live_tracker():
    from test_handoff import ScheduledConfidence, session

    count = 400
    manifest = SequenceManifest(
        "0.3", "confidence-unit", "confidence-family", "val", "short_occlusion",
        "synthetic_fixture", list(range(count)), 1, 4, 6,
        [QuerySpec("p0", (1.0, 1.0), "object"), QuerySpec("p1", (3.0, 2.0), "object")],
        "/must/not/read/annotations.json", "frame0_camera", 8, list(SIX_WAY_LENGTHS),
    )
    run = run_policy_session(
        session(frames=count, backend=ScheduledConfidence([0.1, 0.45, 0.95])),
        manifest, list(range(count)), "confidence_six_direct",
    )
    actions = [record["decision"]["action"] for record in run.decisions]
    assert actions[:4] == [48, 128, 80, 32]
    assert set(actions[3:]) == {32}
    assert run.result.result_version == "0.3"
    assert run.result.optional_signals["policy_execution"]["confidence_edges"] == list(DEFAULT_CONFIDENCE_EDGES)
    assert run.result.optional_signals["policy_execution"]["threshold_tuned"] is False
