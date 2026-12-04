"""State-boundary checks with an independent, deterministic moving 3D scene."""

import json

import numpy as np
import pytest

from adaptive_point4d.contracts import QuerySpec, SequenceManifest, SIX_WAY_LENGTHS
from adaptive_point4d.handoff import Appearance, TrackerSession
from adaptive_point4d.runner import run_policy_session
from adaptive_point4d.scheduler import LENGTHS, choose_length


def apply(points, transform):
    scale, rotation, translation = transform
    return scale * (points @ rotation.T) + translation


def inverse(points, transform):
    scale, rotation, translation = transform
    return ((points - translation) @ rotation) / scale


class SceneBackend:
    measured = False
    overlap_strategy = "smooth"

    def __init__(self, bias=0.0):
        self.bias = bias
        self.calls = []
        self.velocity = np.array([[0.002, 0.003, -0.001], [-0.003, 0.002, 0.001]])

    def synchronize(self):
        pass

    def reset_peak_memory(self):
        pass

    def memory(self):
        return {"peak_cuda_allocated_bytes": None, "peak_cuda_reserved_bytes": None}

    @staticmethod
    def transform(start):
        angle = start * 0.005
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                             [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
        return 1 + start * 0.005, rotation, np.array([start * 0.01, -0.03 * start, start * 0.001])

    def encode(self, frames):
        return {"frames": tuple(frames), "transform": self.transform(frames[0])}

    def lift(self, cache, uv):
        world = np.column_stack([uv * 0.01, np.full(len(uv), 2.0)])
        return apply(world, cache["transform"])

    def geometry(self, cache, local_frames):
        # Non-coplanar reference points, moving identically in the two chunk views.
        grid = np.random.default_rng(12).normal(size=(20, 3))
        grid[:, 2] += 4
        return np.concatenate([apply(grid + 0.001 * cache["frames"][i], cache["transform"])
                               for i in local_frames])

    def align(self, old, new):
        old_mean, new_mean = old.mean(0), new.mean(0)
        x, y = old - old_mean, new - new_mean
        u, singular, vt = np.linalg.svd(y.T @ x / len(x))
        sign = np.eye(3)
        sign[-1, -1] = np.linalg.det(u @ vt)
        rotation = u @ sign @ vt
        scale = np.sum(singular * np.diag(sign)) / np.mean(np.sum(x * x, axis=1))
        return scale, rotation, new_mean - scale * rotation @ old_mean

    def project(self, xyz, cache):
        return xyz[:, :2] / xyz[:, 2:] * 100

    def decode(self, cache, xyz, uv, n_local, appearance):
        start = cache["frames"][0]
        anchor = inverse(xyz, cache["transform"])
        # Every pass is anchored to the supplied same-time query, not an oracle.
        world = anchor[None] + np.arange(n_local)[:, None, None] * self.velocity[None]
        world[..., 0] += self.bias * start
        descriptor = Appearance(np.arange(6).reshape(1, 2, 3).astype(np.float32))
        if appearance is not None:
            np.testing.assert_array_equal(appearance.values, descriptor.values)
        self.calls.append({"start": start, "xyz": xyz.copy(),
                           "appearance": appearance, "anchor": anchor.copy()})
        return apply(world, cache["transform"]), np.full((n_local, len(xyz)), start + 1), descriptor

    def release(self, cache):
        pass


def session(frames=160, backend=None):
    return TrackerSession(None, np.zeros((frames, 4, 6, 3), dtype=np.uint8),
                          np.array([[1, 1], [3, 2]], dtype=np.float32),
                          backend=backend or SceneBackend())


def test_same_time_handoff_transform_original_appearance_and_stitching():
    backend = SceneBackend()
    tracker = session(backend=backend)
    prefix = tracker.initial(48)
    advanced = tracker.advance(prefix, 64)
    assert (advanced.start_frame, advanced.end_frame) == (40, 103)
    assert prefix.committed_until == 39
    assert advanced.committed_until == 95
    assert backend.calls[1]["start"] == 40
    np.testing.assert_allclose(backend.calls[1]["anchor"], prefix.traj[40], atol=1e-6)
    np.testing.assert_array_equal(backend.calls[1]["appearance"].values, prefix.appearance.values)
    expected = prefix.traj[0][None] + np.arange(104)[:, None, None] * backend.velocity
    np.testing.assert_allclose(advanced.traj, expected, atol=2e-6)
    # The cumulative transform maps global values to this chunk's frame-0 coords.
    np.testing.assert_allclose(apply(advanced.passes[-1].traj_global, advanced.transform),
                               advanced.passes[-1].pred_local, atol=2e-6)
    assert advanced.passes[-1].input_state_id == prefix.state_id
    assert not advanced.passes[-1].costs["measured"]


def test_branch_order_independence_and_strong_array_immutability():
    tracker = session(backend=SceneBackend(bias=0.0002))
    incoming = tracker.initial(48)
    before = incoming.traj.copy()
    a = tracker.advance(incoming, 48)
    b = tracker.advance(incoming, 64)
    b_again = tracker.advance(incoming, 64)
    a_again = tracker.advance(incoming, 48)
    assert a.state_id == a_again.state_id
    assert b.state_id == b_again.state_id
    np.testing.assert_array_equal(a.traj, a_again.traj)
    np.testing.assert_array_equal(b.traj, b_again.traj)
    np.testing.assert_array_equal(incoming.traj, before)
    for array in (incoming.traj, incoming.conf, incoming.overlap_geometry,
                  incoming.appearance.values, incoming.passes[-1].pred_local,
                  incoming.transform[1]):
        with pytest.raises(ValueError):
            array.setflags(write=True)
        with pytest.raises(ValueError):
            array.flat[0] = 10
    with pytest.raises(TypeError):
        incoming.passes[-1].costs["runtime_s"] = 0
    assert not np.shares_memory(incoming.traj, a.traj)
    assert not np.shares_memory(a.traj, b.traj)


def test_overlap_remains_provisional_and_committed_prefix_never_changes():
    tracker = session(backend=SceneBackend(bias=0.001))
    first = tracker.initial(48)
    second = tracker.advance(first, 48)
    np.testing.assert_array_equal(first.traj[:40], second.traj[:40])
    # First overlap frame gets weight zero; the last gets weight one.
    np.testing.assert_allclose(second.traj[40], first.traj[40])
    np.testing.assert_allclose(second.traj[47], second.passes[-1].traj_global[7])
    weight = 3 / 7
    expected = (1 - weight) * first.traj[43] + weight * second.passes[-1].traj_global[3]
    np.testing.assert_allclose(second.traj[43], expected, atol=1e-7)
    assert not np.array_equal(first.traj[47], second.traj[47])


def test_handoff_uses_raw_old_prediction_not_smoothed_global_overlap():
    backend = SceneBackend(bias=0.001)
    tracker = session(backend=backend)
    first = tracker.initial(48)
    second = tracker.advance(first, 48)
    third = tracker.advance(second, 48)
    # New start 80 is old chunk local frame 40. This catches timestamp and
    # coordinate-frame substitutions, even after nontrivial accumulated Sim(3).
    expected_global = inverse(second.passes[-1].pred_local[40], second.transform)
    np.testing.assert_allclose(backend.calls[-1]["anchor"], expected_global, atol=2e-6)
    assert third.start_frame == 80


def test_terminal_span_and_progress_cross_session_rejection():
    tracker = session(frames=105)
    state = tracker.initial(48)
    state = tracker.advance(state, 48)
    state = tracker.advance(state, 64)
    assert state.is_complete and state.committed_until == 104
    assert (state.passes[-1].start, state.passes[-1].end, state.passes[-1].length) == (80, 104, 25)
    assert state.passes[-1].terminal
    with pytest.raises(ValueError, match="completed"):
        tracker.advance(state, 48)
    other = session(frames=105)
    with pytest.raises(ValueError, match="different tracker session"):
        other.advance(tracker.initial(48), 48)
    with pytest.raises(ValueError, match="32, 48, 64, 80, 96, or 128"):
        tracker.initial(16)
    full = session(frames=48).initial(48)
    assert full.is_complete and not full.passes[0].terminal


def test_prefer_last_overlap_matches_upstream_strategy():
    backend = SceneBackend(bias=0.001)
    backend.overlap_strategy = "prefer_last"
    tracker = session(backend=backend)
    first = tracker.initial(48)
    second = tracker.advance(first, 48)
    np.testing.assert_allclose(second.traj[40:88], second.passes[-1].traj_global)
    np.testing.assert_array_equal(second.traj[:40], first.traj[:40])


def test_fixed32_and_mixed_lengths_keep_the_exact_handoff_timestamp():
    backend = SceneBackend()
    tracker = session(backend=backend)
    first = tracker.initial(32)
    second = tracker.advance(first, 32)
    assert (first.end_frame, first.committed_until) == (31, 23)
    assert (second.start_frame, second.end_frame, second.committed_until) == (24, 55, 47)
    np.testing.assert_allclose(backend.calls[1]["anchor"], first.traj[24], atol=1e-6)
    np.testing.assert_array_equal(backend.calls[1]["appearance"].values, first.appearance.values)
    third = tracker.advance(second, 48)
    assert (third.start_frame, third.end_frame) == (48, 95)
    expected = inverse(second.passes[-1].pred_local[24], second.transform)
    np.testing.assert_allclose(backend.calls[2]["anchor"], expected, atol=1e-6)
    fourth = tracker.advance(third, 64)
    assert (fourth.start_frame, fourth.end_frame) == (88, 151)
    expected = first.traj[0][None] + np.arange(152)[:, None, None] * backend.velocity
    np.testing.assert_allclose(fourth.traj, expected, atol=3e-6)
    assert second.passes[-1].costs["encoded_frames"] == 32
    assert second.passes[-1].requested_length == 32
    assert not second.passes[-1].costs["measured"]


def test_32_retry_discards_48_peek_without_committing_its_extra_frames():
    tracker = session(backend=SceneBackend(bias=0.001))
    incoming = tracker.initial(48)
    before = incoming.traj.copy()
    peek48 = tracker.advance(incoming, 48)
    short = tracker.advance(incoming, 32)
    long = tracker.advance(incoming, 64)
    short_again = tracker.advance(incoming, 32)
    assert (short.start_frame, short.end_frame, short.committed_until) == (40, 71, 63)
    assert (peek48.end_frame, long.end_frame) == (87, 103)
    assert short.state_id == short_again.state_id
    np.testing.assert_array_equal(short.traj, short_again.traj)
    np.testing.assert_array_equal(incoming.traj, before)
    np.testing.assert_array_equal(short.traj[:40], incoming.traj[:40])
    continuation = tracker.advance(short, 32)
    assert (continuation.start_frame, continuation.end_frame) == (64, 95)
    np.testing.assert_array_equal(continuation.traj[:64], short.traj[:64])
    assert len(continuation.passes) == 3  # The discarded 48/64 passes never enter accepted state.
    assert continuation.passes[-1].input_state_id == short.state_id
    assert not np.shares_memory(short.traj, long.traj)


def test_fixed32_terminal_window_and_completion_keep_forward_progress():
    tracker = session(frames=65)
    state = tracker.initial(32)
    state = tracker.advance(state, 32)
    state = tracker.advance(state, 32)
    assert [(p.start, p.end, p.length) for p in state.passes] == [(0, 31, 32), (24, 55, 32), (48, 64, 17)]
    assert state.passes[-1].terminal and state.passes[-1].requested_length == 32
    assert state.is_complete and state.committed_until == 64
    with pytest.raises(ValueError, match="completed"):
        tracker.advance(state, 32)
    full = session(frames=32).initial(32)
    assert full.is_complete and not full.passes[-1].terminal


def test_session_executes_every_length_the_scheduler_can_return():
    for length in SIX_WAY_LENGTHS:
        snap = session(frames=length).initial(length)
        assert snap.passes[-1].requested_length == length
        assert snap.passes[-1].length == length
    with pytest.raises(ValueError, match="32, 48, 64, 80, 96, or 128"):
        session(frames=40).initial(24)
    with pytest.raises(ValueError, match="32, 48, 64, 80, 96, or 128"):
        session(frames=40).initial(True)


def test_learned_scheduler_drives_the_real_tracker_past_64(tmp_path):
    intercept = [0.1 if length == 128 else 1.0 for length in LENGTHS]
    zeros = [0.0] * len(LENGTHS)
    saved = {
        "scheduler_version": "0.3",
        "evidence_gate": "passed",
        "selected_model": "linear",
        "lambda_m_per_gib": 0.0,
        "lengths": list(LENGTHS),
        "models": {"linear": {
            "kind": "linear", "history": False,
            "x_scale": {"mean": [0.0, 0.0, 0.0], "std": [1.0, 1.0, 1.0]},
            "coef": [zeros, zeros, zeros, intercept],
        }},
    }
    scheduler = tmp_path / "scheduler.json"
    scheduler.write_text(json.dumps(saved))
    config = tmp_path / "policy.json"
    config.write_text(json.dumps({"scheduler_path": str(scheduler), "model_name": "linear"}))
    count = 300
    manifest = SequenceManifest(
        "0.3", "dynamic-unit", "dynamic-family", "val", "short_occlusion",
        "synthetic_fixture", list(range(count)), 1, 4, 6,
        [QuerySpec("p0", (1.0, 1.0), "object"), QuerySpec("p1", (3.0, 2.0), "object")],
        "/must/not/read/annotations.json", "frame0_camera", 8, list(SIX_WAY_LENGTHS),
    )
    run = run_policy_session(
        session(frames=count), manifest, list(range(count)), "learned_direct", config_path=config,
    )
    actions = [record["decision"]["action"] for record in run.decisions]
    assert actions[0] == 48
    assert actions[1:] == [128] * (len(actions) - 1)
    assert run.result.result_version == "0.3"
    requested = [entry["requested_length"] for entry in run.passes if entry["accepted"]]
    assert requested[0] == 48 and set(requested[1:]) == {128}


class ScheduledConfidence(SceneBackend):
    """Each finished chunk reports one scripted confidence, so the scheduler can change its mind."""

    def __init__(self, levels):
        super().__init__()
        self.levels = list(levels)
        self.seen = 0

    def decode(self, cache, xyz, uv, n_local, appearance):
        traj, _, descriptor = super().decode(cache, xyz, uv, n_local, appearance)
        level = self.levels[min(self.seen, len(self.levels) - 1)]
        self.seen += 1
        return traj, np.full((n_local, len(xyz)), level, dtype=float), descriptor


def test_one_session_changes_window_every_step():
    lengths = [48, 32, 128, 80, 64, 96, 48]
    tracker = session(frames=600)
    state = None
    previous = None
    seen = []
    for length in lengths:
        state = tracker.initial(length) if state is None else tracker.advance(state, length)
        window = state.passes[-1]
        start = 0 if previous is None else previous.end_frame - tracker.overlap + 1
        assert (window.start, window.requested_length, window.length) == (start, length, length)
        assert window.end == start + length - 1
        if previous is not None:
            kept = previous.committed_until + 1
            np.testing.assert_array_equal(state.traj[:kept], previous.traj[:kept])
        previous = state
        seen.append(length)
    assert seen == lengths
    assert len(set(seen)) == 6
    assert state.committed_until == state.end_frame - tracker.overlap


def _variety_scheduler(path):
    """Linear scores whose winner moves 32, 48, 64, 80, 96, 128 as confidence goes 1 through 6."""

    slopes = [5.0, 4.0, 3.0, 2.0, 1.0, 0.0]
    intercepts = [0.0, 1.5, 4.0, 7.5, 12.0, 17.5]
    saved = {
        "scheduler_version": "0.3",
        "evidence_gate": "passed",
        "selected_model": "linear",
        "lambda_m_per_gib": 0.0,
        "lengths": list(LENGTHS),
        "models": {"linear": {
            "kind": "linear", "history": False,
            "x_scale": {"mean": [0.0, 0.0, 0.0], "std": [1.0, 1.0, 1.0]},
            "coef": [slopes, [0.0] * 6, [0.0] * 6, intercepts],
        }},
    }
    path.write_text(json.dumps(saved))
    return saved


def test_learned_scheduler_changes_window_inside_one_video(tmp_path):
    saved = _variety_scheduler(tmp_path / "scheduler.json")
    expected = {1: 32, 2: 48, 3: 64, 4: 80, 5: 96, 6: 128}
    for level, length in expected.items():
        row = {
            "confidence_median": float(level),
            "confidence_lower_quantile": float(level),
            "low_confidence_fraction": 0.0,
        }
        assert choose_length(saved, row) == length
    config = tmp_path / "policy.json"
    config.write_text(json.dumps({
        "scheduler_path": str(tmp_path / "scheduler.json"),
        "model_name": "linear",
    }))
    count = 500
    manifest = SequenceManifest(
        "0.3", "dynamic-variety", "dynamic-family", "val", "short_occlusion",
        "synthetic_fixture", list(range(count)), 1, 4, 6,
        [QuerySpec("p0", (1.0, 1.0), "object"), QuerySpec("p1", (3.0, 2.0), "object")],
        "/must/not/read/annotations.json", "frame0_camera", 8, list(SIX_WAY_LENGTHS),
    )
    run = run_policy_session(
        session(frames=count, backend=ScheduledConfidence([1, 2, 3, 4, 5, 6])),
        manifest, list(range(count)), "learned_direct", config_path=config,
    )
    actions = [record["decision"]["action"] for record in run.decisions]
    assert actions[:7] == [48, 32, 48, 64, 80, 96, 128]
    assert set(actions[7:]) <= {128}
    assert set(actions) == set(SIX_WAY_LENGTHS)
    accepted = [entry for entry in run.passes if entry["accepted"]]
    previous_end = None
    for entry, action in zip(accepted, actions):
        window = entry["window"]
        start = 0 if previous_end is None else previous_end - 7
        assert entry["requested_length"] == action
        assert window["model_start"] == start
        assert window["length"] == min(action, count - start)
        assert window["model_end"] == start + window["length"] - 1
        previous_end = window["model_end"]
    assert previous_end == count - 1
