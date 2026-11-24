"""Shared records for Part A (runs Point4D) and Part B (scores and chooses).

Version 0.1. Part A should read and write these objects rather than a second format.
Explicit version 0.2 adds a 32-frame action and three-way candidate records.
Explicit version 0.3 adds 80, 96, and 128 for the learned direct scheduler.
Legacy defaults and menus remain version 0.1. Version 0.2 stays 32, 48, and 64.

Files Part B writes
  sequence manifest: which clip, split, frames, queries, and where ground truth lives.
  policy decision: 48 or 64 before a run, or accept/extend after a 48-frame pass.

Files Part A writes
  chunk result: aligned tracks, confidence, the candidate window, and measured cost.
  paired record: the 48-branch and the 64-branch from the same saved state.

Ground truth stays in the ground-truth file and in label records. It is not a
field on a feature record or a policy decision.

Overlap is 8. The candidate lengths are 48 and 64. A final window may be shorter
only when ``terminal`` is true. Inclusive frame indices: after a chunk ending at
``e``, the next chunk starts at ``e - 8 + 1``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

CONTRACT_VERSION = "0.1"
MANIFEST_VERSION = "0.1"
RESULT_VERSION = "0.1"
PAIRED_VERSION = "0.1"
FEATURE_VERSION = "confidence-v1"
LABEL_VERSION = "0.1"
POLICY_VERSION = "0.1"
GROUND_TRUTH_VERSION = "0.1"

# Legacy defaults remain 0.1: old artifacts must never silently gain a new action.
THREE_WAY_VERSION = "0.2"
SIX_WAY_VERSION = "0.3"
TRIPLE_VERSION = THREE_WAY_VERSION
SUPPORTED_MANIFEST_VERSIONS = (MANIFEST_VERSION, THREE_WAY_VERSION, SIX_WAY_VERSION)
SUPPORTED_RESULT_VERSIONS = (RESULT_VERSION, THREE_WAY_VERSION, SIX_WAY_VERSION)
SUPPORTED_POLICY_VERSIONS = (POLICY_VERSION, THREE_WAY_VERSION, SIX_WAY_VERSION)
SUPPORTED_VERSIONS = SUPPORTED_MANIFEST_VERSIONS

OVERLAP = 8
LENGTHS = (48, 64)
THREE_WAY_LENGTHS = (32, 48, 64)
SIX_WAY_LENGTHS = (32, 48, 64, 80, 96, 128)
SUPPORTED_LENGTHS = SIX_WAY_LENGTHS
DISTANCE_THRESHOLDS_M = (0.1, 0.3, 0.5, 1.0)
COORDINATE_FRAME = "frame0_camera"
INPUT_HEIGHT = 294
INPUT_WIDTH = 518

SPLITS = ("train", "val", "test")
CONDITIONS = (
    "mixed_natural_occlusions",
    "no_occlusion",
    "short_occlusion",
    "reappearance_only_in_64",
    "occlusion_beyond_both",
)
EXAMPLE_ORIGINS = ("selected_existing", "controlled_render", "synthetic_fixture")
AVAILABILITY = ("previous_accepted", "standard_pass")
POLICY_MODES = ("direct", "extend")
DIRECT_ACTIONS = (48, 64)
EXTEND_ACTIONS = ("accept", "extend")
THREE_WAY_EXTEND_ACTIONS = ("shorten", "accept", "extend")

FORBIDDEN_FEATURE_KEYS = {
    "ground_truth",
    "trajectories_gt",
    "visibility",
    "annotation",
    "annotations",
    "valid",
    "error",
    "error_32",
    "error_48",
    "error_64",
    "error_80",
    "error_96",
    "error_128",
    "benefit",
    "hindsight",
    "hindsight_choice",
    "occlusion",
}


def lengths_for_version(version: str) -> tuple[int, ...]:
    """Return an explicit action menu without changing any legacy defaults."""
    if version == "0.1":
        return LENGTHS
    if version == THREE_WAY_VERSION:
        return THREE_WAY_LENGTHS
    if version == SIX_WAY_VERSION:
        return SIX_WAY_LENGTHS
    raise ValueError(f"unsupported contract version {version}")


@dataclass
class QuerySpec:
    query_id: str
    pixel_xy: tuple[float, float]
    object_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "pixel_xy": [float(self.pixel_xy[0]), float(self.pixel_xy[1])],
            "object_id": self.object_id,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> QuerySpec:
        pixel = raw["pixel_xy"]
        if len(pixel) != 2:
            raise ValueError(f"pixel_xy must have two values, got {pixel}")
        return cls(str(raw["query_id"]), (float(pixel[0]), float(pixel[1])), str(raw["object_id"]))


@dataclass
class CostRecord:
    """Computation for one export. ``measured`` is false for synthetic fixtures."""

    runtime_s: float | None
    flops: float | None
    peak_memory_mb: float | None
    n_passes: int
    measured: bool = False
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> CostRecord:
        n_passes = int(raw["n_passes"])
        if n_passes < 1:
            raise ValueError("n_passes counts every Point4D call, including discarded passes")
        return cls(
            runtime_s=_optional_float(raw.get("runtime_s")),
            flops=_optional_float(raw.get("flops")),
            peak_memory_mb=_optional_float(raw.get("peak_memory_mb")),
            n_passes=n_passes,
            measured=bool(raw.get("measured", False)),
            notes=str(raw.get("notes", "")),
        )

    def require_measured(self) -> None:
        if not self.measured or self.runtime_s is None or self.peak_memory_mb is None:
            raise ValueError(
                "A real run needs measured=true, runtime_s, and peak_memory_mb. "
                "FLOPs may stay null when the profiler cannot count them."
            )


@dataclass
class SequenceManifest:
    manifest_version: str
    sequence_id: str
    scene_family_id: str
    split: str
    condition: str
    example_origin: str
    frame_ids: list[int]
    sampling_stride: int
    input_height: int
    input_width: int
    queries: list[QuerySpec]
    annotation_path: str
    coordinate_frame: str
    overlap: int
    lengths: list[int]

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        raw["queries"] = [query.to_dict() for query in self.queries]
        return raw

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SequenceManifest:
        manifest = cls(
            manifest_version=str(raw["manifest_version"]),
            sequence_id=str(raw["sequence_id"]),
            scene_family_id=str(raw["scene_family_id"]),
            split=str(raw["split"]),
            condition=str(raw["condition"]),
            example_origin=str(raw["example_origin"]),
            frame_ids=[int(frame) for frame in raw["frame_ids"]],
            sampling_stride=int(raw["sampling_stride"]),
            input_height=int(raw["input_height"]),
            input_width=int(raw["input_width"]),
            queries=[QuerySpec.from_dict(query) for query in raw["queries"]],
            annotation_path=str(raw["annotation_path"]),
            coordinate_frame=str(raw["coordinate_frame"]),
            overlap=int(raw["overlap"]),
            lengths=[int(length) for length in raw["lengths"]],
        )
        validate_manifest(manifest)
        return manifest


@dataclass
class ChunkWindow:
    start: int
    end: int
    length: int
    role: str
    terminal: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any], *, version: str = RESULT_VERSION) -> ChunkWindow:
        window = cls(
            start=int(raw["start"]),
            end=int(raw["end"]),
            length=int(raw["length"]),
            role=str(raw["role"]),
            terminal=bool(raw.get("terminal", False)),
        )
        validate_window(window, version=version)
        return window


@dataclass
class ChunkResult:
    """Predictions Part A exports. ``frame_ids`` cover the candidate plus any continuation."""

    result_version: str
    sequence_id: str
    state_id: str
    config_id: str
    length: int
    overlap: int
    candidate_start: int
    candidate_end: int
    terminal: bool
    frame_ids: list[int]
    query_ids: list[str]
    trajectories_global: np.ndarray
    confidence: np.ndarray
    windows: list[ChunkWindow]
    costs: CostRecord
    coordinate_frame: str
    input_state_id: str
    optional_signals: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "result_version": self.result_version,
            "sequence_id": self.sequence_id,
            "state_id": self.state_id,
            "config_id": self.config_id,
            "length": self.length,
            "overlap": self.overlap,
            "candidate_start": self.candidate_start,
            "candidate_end": self.candidate_end,
            "terminal": self.terminal,
            "frame_ids": [int(frame) for frame in self.frame_ids],
            "query_ids": list(self.query_ids),
            "trajectories_global": _array_to_json(self.trajectories_global),
            "confidence": _array_to_json(self.confidence),
            "windows": [window.to_dict() for window in self.windows],
            "costs": self.costs.to_dict(),
            "coordinate_frame": self.coordinate_frame,
            "input_state_id": self.input_state_id,
            "optional_signals": self.optional_signals,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ChunkResult:
        result = cls(
            result_version=str(raw["result_version"]),
            sequence_id=str(raw["sequence_id"]),
            state_id=str(raw["state_id"]),
            config_id=str(raw["config_id"]),
            length=int(raw["length"]),
            overlap=int(raw["overlap"]),
            candidate_start=int(raw["candidate_start"]),
            candidate_end=int(raw["candidate_end"]),
            terminal=bool(raw["terminal"]),
            frame_ids=[int(frame) for frame in raw["frame_ids"]],
            query_ids=[str(query_id) for query_id in raw["query_ids"]],
            trajectories_global=_json_to_array(raw["trajectories_global"], dtype=float),
            confidence=_json_to_array(raw["confidence"], dtype=float),
            windows=[ChunkWindow.from_dict(window, version=str(raw["result_version"]))
                     for window in raw["windows"]],
            costs=CostRecord.from_dict(raw["costs"]),
            coordinate_frame=str(raw["coordinate_frame"]),
            input_state_id=str(raw["input_state_id"]),
            optional_signals=dict(raw.get("optional_signals", {})),
        )
        validate_chunk_result(result)
        return result


@dataclass
class GroundTruth:
    ground_truth_version: str
    sequence_id: str
    coordinate_frame: str
    frame_ids: list[int]
    query_ids: list[str]
    trajectories: np.ndarray
    visibility: np.ndarray
    valid: np.ndarray

    def to_dict(self) -> dict[str, Any]:
        return {
            "ground_truth_version": self.ground_truth_version,
            "sequence_id": self.sequence_id,
            "coordinate_frame": self.coordinate_frame,
            "frame_ids": [int(frame) for frame in self.frame_ids],
            "query_ids": list(self.query_ids),
            "trajectories": _array_to_json(self.trajectories),
            "visibility": _bool_array_to_json(self.visibility),
            "valid": _bool_array_to_json(self.valid),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> GroundTruth:
        ground_truth = cls(
            ground_truth_version=str(raw["ground_truth_version"]),
            sequence_id=str(raw["sequence_id"]),
            coordinate_frame=str(raw["coordinate_frame"]),
            frame_ids=[int(frame) for frame in raw["frame_ids"]],
            query_ids=[str(query_id) for query_id in raw["query_ids"]],
            trajectories=_json_to_array(raw["trajectories"], dtype=float),
            visibility=_json_to_array(raw["visibility"], dtype=bool),
            valid=_json_to_array(raw["valid"], dtype=bool),
        )
        _check_array_layout(
            "ground truth",
            ground_truth.frame_ids,
            ground_truth.query_ids,
            ground_truth.trajectories,
            ground_truth.visibility,
        )
        if ground_truth.valid.shape != ground_truth.visibility.shape:
            raise ValueError("valid and visibility must have the same shape")
        return ground_truth


@dataclass
class PairedRecord:
    paired_version: str
    pair_id: str
    sequence_id: str
    incoming_state_id: str
    scoring_frame_ids: list[int]
    query_ids: list[str]
    endpoint_frame: int
    continuation_policy: str
    branch_48: ChunkResult
    branch_64: ChunkResult

    def to_dict(self) -> dict[str, Any]:
        return {
            "paired_version": self.paired_version,
            "pair_id": self.pair_id,
            "sequence_id": self.sequence_id,
            "incoming_state_id": self.incoming_state_id,
            "scoring_frame_ids": [int(frame) for frame in self.scoring_frame_ids],
            "query_ids": list(self.query_ids),
            "endpoint_frame": int(self.endpoint_frame),
            "continuation_policy": self.continuation_policy,
            "branch_48": self.branch_48.to_dict(),
            "branch_64": self.branch_64.to_dict(),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> PairedRecord:
        paired = cls(
            paired_version=str(raw["paired_version"]),
            pair_id=str(raw["pair_id"]),
            sequence_id=str(raw["sequence_id"]),
            incoming_state_id=str(raw["incoming_state_id"]),
            scoring_frame_ids=[int(frame) for frame in raw["scoring_frame_ids"]],
            query_ids=[str(query_id) for query_id in raw["query_ids"]],
            endpoint_frame=int(raw["endpoint_frame"]),
            continuation_policy=str(raw["continuation_policy"]),
            branch_48=_load_branch(raw["branch_48"]),
            branch_64=_load_branch(raw["branch_64"]),
        )
        validate_paired_record(paired)
        return paired


@dataclass
class TripleRecord:
    """Version 0.2 candidates from one actual predicted incoming snapshot."""

    triple_version: str
    triple_id: str
    sequence_id: str
    incoming_state_id: str
    scoring_frame_ids: list[int]
    query_ids: list[str]
    endpoint_frame: int
    continuation_policy: str
    branch_32: ChunkResult
    branch_48: ChunkResult
    branch_64: ChunkResult

    branch_80: ChunkResult | None = None
    branch_96: ChunkResult | None = None
    branch_128: ChunkResult | None = None

    @property
    def branches(self) -> dict[int, ChunkResult]:
        return {n: getattr(self, f"branch_{n}") for n in SIX_WAY_LENGTHS if getattr(self, f"branch_{n}") is not None}

    def to_dict(self) -> dict[str, Any]:
        return {"triple_version": self.triple_version, "triple_id": self.triple_id,
                "sequence_id": self.sequence_id, "incoming_state_id": self.incoming_state_id,
                "scoring_frame_ids": list(self.scoring_frame_ids), "query_ids": list(self.query_ids),
                "endpoint_frame": self.endpoint_frame, "continuation_policy": self.continuation_policy,
                **{f"branch_{length}": branch.to_dict() for length, branch in self.branches.items()}}

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> TripleRecord:
        result = cls(
            triple_version=str(raw["triple_version"]), triple_id=str(raw["triple_id"]),
            sequence_id=str(raw["sequence_id"]), incoming_state_id=str(raw["incoming_state_id"]),
            scoring_frame_ids=[int(frame) for frame in raw["scoring_frame_ids"]],
            query_ids=[str(query) for query in raw["query_ids"]], endpoint_frame=int(raw["endpoint_frame"]),
            continuation_policy=str(raw["continuation_policy"]),
            branch_32=_load_branch(raw["branch_32"]), branch_48=_load_branch(raw["branch_48"]),
            branch_64=_load_branch(raw["branch_64"]),
        )
        for length in (80, 96, 128):
            if f"branch_{length}" in raw:
                setattr(result, f"branch_{length}", _load_branch(raw[f"branch_{length}"]))
        validate_triple_record(result)
        return result


@dataclass
class FeatureRecord:
    feature_version: str
    sequence_id: str
    state_id: str
    availability: str
    query_ids: list[str]
    confidence_median: float | None
    confidence_lower_quantile: float | None
    low_confidence_fraction: float | None
    per_query_confidence_median: list[float | None]
    missing: bool

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        reject_feature_keys(raw)
        return raw

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> FeatureRecord:
        reject_feature_keys(raw)
        availability = str(raw["availability"])
        if availability not in AVAILABILITY:
            raise ValueError(f"availability must be one of {AVAILABILITY}")
        return cls(
            feature_version=str(raw["feature_version"]),
            sequence_id=str(raw["sequence_id"]),
            state_id=str(raw["state_id"]),
            availability=availability,
            query_ids=[str(query_id) for query_id in raw["query_ids"]],
            confidence_median=_optional_float(raw.get("confidence_median")),
            confidence_lower_quantile=_optional_float(raw.get("confidence_lower_quantile")),
            low_confidence_fraction=_optional_float(raw.get("low_confidence_fraction")),
            per_query_confidence_median=[
                _optional_float(value) for value in raw["per_query_confidence_median"]
            ],
            missing=bool(raw["missing"]),
        )


@dataclass
class PolicyDecision:
    policy_version: str
    policy_name: str
    mode: str
    action: int | str
    feature_version: str
    sequence_id: str
    state_id: str
    availability: str
    seed: int | None = None

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        reject_feature_keys(raw)
        return raw

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> PolicyDecision:
        reject_feature_keys(raw)
        decision = cls(
            policy_version=str(raw["policy_version"]),
            policy_name=str(raw["policy_name"]),
            mode=str(raw["mode"]),
            action=raw["action"],
            feature_version=str(raw["feature_version"]),
            sequence_id=str(raw["sequence_id"]),
            state_id=str(raw["state_id"]),
            availability=str(raw["availability"]),
            seed=None if raw.get("seed") is None else int(raw["seed"]),
        )
        validate_decision(decision)
        return decision


@dataclass
class LabelRecord:
    label_version: str
    pair_id: str
    sequence_id: str
    split: str
    scoring_frame_ids: list[int]
    query_ids: list[str]
    error_48: float | None
    error_64: float | None
    benefit: float | None
    scale_48: float
    scale_64: float
    costs_48: CostRecord
    costs_64: CostRecord
    hindsight_choice: str
    hindsight_is_diagnostic: bool = True

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        raw["costs_48"] = self.costs_48.to_dict()
        raw["costs_64"] = self.costs_64.to_dict()
        raw["hindsight_is_diagnostic"] = True
        return raw


def next_start(previous_end: int, overlap: int = OVERLAP) -> int:
    """First frame of the next chunk. For a chunk ending at 47 this is 40."""

    if overlap < 1:
        raise ValueError("overlap must be positive")
    return int(previous_end) - int(overlap) + 1


def candidate_end(start: int, length: int) -> int:
    if length < 1:
        raise ValueError("length must be positive")
    return int(start) + int(length) - 1


def resolve_window(start: int, desired_length: int, last_frame: int) -> tuple[int, int, bool]:
    """Return ``(end, length, terminal)``. A short ending is explicit, never padded."""

    if start > last_frame:
        raise ValueError(f"window start {start} is after the last frame {last_frame}")
    full_end = candidate_end(start, desired_length)
    if full_end <= last_frame:
        return full_end, desired_length, False
    end = int(last_frame)
    return end, end - int(start) + 1, True


def assert_forward_progress(previous_end: int, new_end: int) -> None:
    if int(new_end) <= int(previous_end):
        raise ValueError(
            f"the next window must end after {previous_end}; got {new_end}"
        )


def validate_window(window: ChunkWindow, *, version: str = RESULT_VERSION) -> None:
    lengths = lengths_for_version(version)
    if window.role not in {"candidate", "continuation", "fixed"}:
        raise ValueError(f"unknown window role {window.role}")
    if window.end < window.start:
        raise ValueError("window end is before its start")
    expected = window.end - window.start + 1
    if window.length != expected:
        raise ValueError(
            f"window length {window.length} does not match inclusive span {expected}"
        )
    if window.terminal:
        return
    if window.length not in lengths:
        raise ValueError(
            f"a non-terminal window must have length {lengths}; got {window.length}"
        )


def validate_manifest(manifest: SequenceManifest) -> None:
    if manifest.manifest_version not in SUPPORTED_MANIFEST_VERSIONS:
        raise ValueError(f"unsupported manifest version {manifest.manifest_version}")
    if manifest.split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    if manifest.condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {CONDITIONS}")
    if manifest.example_origin not in EXAMPLE_ORIGINS:
        raise ValueError(f"example_origin must be one of {EXAMPLE_ORIGINS}")
    if manifest.overlap != OVERLAP:
        raise ValueError(f"this experiment fixes overlap at {OVERLAP}")
    lengths = lengths_for_version(manifest.manifest_version)
    if list(manifest.lengths) != list(lengths):
        raise ValueError(f"lengths must be {list(lengths)} for manifest {manifest.manifest_version}")
    if manifest.sampling_stride < 1:
        raise ValueError("sampling_stride must be positive")
    if not manifest.frame_ids:
        raise ValueError("frame_ids is empty")
    if list(manifest.frame_ids) != sorted(set(manifest.frame_ids)):
        raise ValueError("frame_ids must be strictly increasing")
    if not manifest.queries:
        raise ValueError("select at least one query")
    object_ids = {query.object_id for query in manifest.queries}
    if len(object_ids) != 1:
        raise ValueError("this version tracks points on one object")
    query_ids = [query.query_id for query in manifest.queries]
    if len(query_ids) != len(set(query_ids)):
        raise ValueError("query ids must be unique")
    if manifest.coordinate_frame != COORDINATE_FRAME:
        raise ValueError(
            f"coordinate_frame must be {COORDINATE_FRAME}, the Point4D demo frame"
        )
    if not manifest.annotation_path:
        raise ValueError("annotation_path tells Part A where ground truth lives")


def validate_split_isolation(manifests: list[SequenceManifest]) -> None:
    """Related renders of one scene stay in a single train, val, or test split."""

    families: dict[str, set[str]] = {}
    for manifest in manifests:
        families.setdefault(manifest.scene_family_id, set()).add(manifest.split)
    mixed = {family: splits for family, splits in families.items() if len(splits) > 1}
    if mixed:
        raise ValueError(f"scene families cross splits: {mixed}")


def validate_chunk_result(result: ChunkResult) -> None:
    if result.result_version not in SUPPORTED_RESULT_VERSIONS:
        raise ValueError(f"unsupported result version {result.result_version}")
    if result.overlap != OVERLAP:
        raise ValueError(f"overlap must be {OVERLAP}")
    if result.coordinate_frame != COORDINATE_FRAME:
        raise ValueError(f"trajectories_global must be in {COORDINATE_FRAME}")
    if result.terminal:
        if result.length < 1:
            raise ValueError("terminal length must be positive")
    elif result.length not in lengths_for_version(result.result_version):
        raise ValueError(f"candidate length must be one of {lengths_for_version(result.result_version)}")
    span = result.candidate_end - result.candidate_start + 1
    if span != result.length:
        raise ValueError(
            f"candidate span {span} does not match length {result.length}"
        )
    if not result.windows:
        raise ValueError("windows lists every chunk in this export")
    roles = {window.role for window in result.windows}
    if "candidate" in roles:
        candidate_windows = [window for window in result.windows if window.role == "candidate"]
        if len(candidate_windows) != 1:
            raise ValueError("a paired branch has one candidate window")
        candidate = candidate_windows[0]
        if (candidate.start, candidate.end, candidate.terminal) != (
            result.candidate_start,
            result.candidate_end,
            result.terminal,
        ):
            raise ValueError("candidate window does not match the result header")
    elif roles == {"fixed"}:
        first = result.windows[0]
        if (first.start, first.end) != (result.candidate_start, result.candidate_end):
            raise ValueError("candidate_start/end record the first fixed window")
        if result.windows[-1].terminal != result.terminal:
            raise ValueError("terminal describes the last fixed window")
    else:
        raise ValueError("windows are one candidate plus continuation, or a fixed schedule")
    frame_set = set(result.frame_ids)
    for window in result.windows:
        validate_window(window, version=result.result_version)
        missing = [frame for frame in range(window.start, window.end + 1) if frame not in frame_set]
        if missing:
            raise ValueError(f"{window.role} window {window.start}-{window.end} is not fully exported")
    _check_array_layout(
        "chunk result",
        result.frame_ids,
        result.query_ids,
        result.trajectories_global,
        result.confidence,
    )
    reject_feature_keys(result.optional_signals)


def validate_paired_record(paired: PairedRecord) -> None:
    if paired.paired_version != PAIRED_VERSION:
        raise ValueError(f"unsupported paired version {paired.paired_version}")
    if paired.branch_48.length != 48 or paired.branch_64.length != 64:
        raise ValueError("branch_48 length is 48 and branch_64 length is 64")
    if paired.branch_48.input_state_id != paired.branch_64.input_state_id:
        raise ValueError("both branches must name the same incoming state")
    if paired.branch_48.input_state_id != paired.incoming_state_id:
        raise ValueError("incoming_state_id does not match the branches")
    if paired.endpoint_frame not in paired.scoring_frame_ids:
        raise ValueError("endpoint_frame is part of the common scoring interval")
    if list(paired.scoring_frame_ids) != sorted(set(paired.scoring_frame_ids)):
        raise ValueError("scoring_frame_ids must be strictly increasing")
    for branch in (paired.branch_48, paired.branch_64):
        missing = [frame for frame in paired.scoring_frame_ids if frame not in set(branch.frame_ids)]
        if missing:
            raise ValueError(
                f"{branch.config_id} is missing scoring frames {missing[:5]}"
            )
        if branch.sequence_id != paired.sequence_id:
            raise ValueError("paired branches must share the sequence id")


def validate_triple_record(triple: TripleRecord) -> None:
    if triple.triple_version not in (TRIPLE_VERSION, SIX_WAY_VERSION):
        raise ValueError(f"unsupported triple version {triple.triple_version}")
    if not triple.incoming_state_id or not triple.triple_id:
        raise ValueError("triple and incoming state IDs must be nonempty")
    if not triple.scoring_frame_ids or triple.scoring_frame_ids != sorted(set(triple.scoring_frame_ids)):
        raise ValueError("triple scoring frames must be nonempty and strictly increasing")
    if triple.endpoint_frame != triple.scoring_frame_ids[-1]:
        raise ValueError("triple common endpoint must be the final scoring frame")
    if not triple.query_ids or len(triple.query_ids) != len(set(triple.query_ids)):
        raise ValueError("triple query IDs must be nonempty and unique")
    if triple.continuation_policy != "fixed_48_overlap_8":
        raise ValueError("three-way diagnostic uses the same fixed-48 continuation")
    if tuple(triple.branches) != lengths_for_version(triple.triple_version):
        raise ValueError("branch menu differs from declared contract version")
    starts = set()
    for length, branch in triple.branches.items():
        validate_chunk_result(branch)
        if branch.result_version != triple.triple_version or branch.length != length or branch.terminal:
            raise ValueError(f"branch_{length} must be an explicit full 0.2 candidate")
        if branch.input_state_id != triple.incoming_state_id:
            raise ValueError("all three candidates must name the actual shared incoming state")
        if branch.sequence_id != triple.sequence_id or branch.query_ids != triple.query_ids:
            raise ValueError("all three branches must use matching sequence/query identities and order")
        if not branch.frame_ids or branch.frame_ids[-1] != triple.endpoint_frame:
            raise ValueError("every branch must end at the common endpoint")
        if any(frame not in set(branch.frame_ids) for frame in triple.scoring_frame_ids):
            raise ValueError("every branch must cover the common scoring frames")
        if (branch.windows[0].role != "candidate"
                or any(window.role != "continuation" for window in branch.windows[1:])):
            raise ValueError("three-way branches contain one candidate followed by continuation")
        if any(window.terminal for window in branch.windows[:-1]):
            raise ValueError("a terminal window may appear only at the end of a three-way branch")
        if any(window.length > 48 for window in branch.windows[1:]):
            raise ValueError("fixed-48 continuation passes cannot exceed length 48, including terminal passes")
        if any(window.length != 48 and not window.terminal for window in branch.windows[1:]):
            raise ValueError("all nonterminal continuation passes must use length 48")
        for previous, current in zip(branch.windows, branch.windows[1:]):
            if current.start != previous.end - OVERLAP + 1 or current.end <= previous.end:
                raise ValueError("three-way continuation must preserve overlap and forward progress")
        if branch.windows[-1].end != triple.endpoint_frame or branch.frame_ids[0] != branch.candidate_start:
            raise ValueError("branch windows/exports must span candidate start through the endpoint")
        if branch.costs.n_passes != len(branch.windows):
            raise ValueError("three-way branch costs must count every candidate/continuation pass")
        starts.add(branch.candidate_start)
    if len(starts) != 1:
        raise ValueError("all three candidates must start at the same source frame")


def validate_decision(decision: PolicyDecision) -> None:
    if decision.policy_version not in SUPPORTED_POLICY_VERSIONS:
        raise ValueError(f"unsupported policy version {decision.policy_version}")
    if decision.mode not in POLICY_MODES:
        raise ValueError(f"mode must be one of {POLICY_MODES}")
    if decision.availability not in AVAILABILITY:
        raise ValueError(f"availability must be one of {AVAILABILITY}")
    if decision.mode == "direct":
        if decision.availability != "previous_accepted":
            raise ValueError("direct selection uses the previously accepted output")
        if int(decision.action) not in lengths_for_version(decision.policy_version):
            raise ValueError(f"direct action must be one of {lengths_for_version(decision.policy_version)}")
        return
    if decision.availability != "standard_pass":
        raise ValueError("inspect-and-extend uses features from the 48-frame pass")
    if decision.policy_version == SIX_WAY_VERSION:
        raise ValueError("version 0.3 chooses a length directly and has no extend action")
    actions = THREE_WAY_EXTEND_ACTIONS if decision.policy_version == THREE_WAY_VERSION else EXTEND_ACTIONS
    if decision.action not in actions:
        raise ValueError(f"extend action must be one of {actions}")


def reject_feature_keys(raw: dict[str, Any]) -> None:
    found = FORBIDDEN_FEATURE_KEYS.intersection(raw)
    if found:
        raise ValueError(
            f"deployment records cannot carry ground truth or labels: {sorted(found)}"
        )


def save_json(path: Path | str, payload: dict[str, Any]) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, indent=2) + "\n")


def load_json(path: Path | str) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def _optional_float(value: Any) -> float | None:
    if value is None:
        return None
    number = float(value)
    if np.isnan(number):
        return None
    return number


def _array_to_json(array: np.ndarray) -> list[Any]:
    converted = _walk_floats(np.asarray(array, dtype=float))
    if not isinstance(converted, list):
        raise ValueError("expected an array of trajectories or confidence")
    return converted


def _walk_floats(array: np.ndarray) -> list[Any] | float | None:
    if array.ndim == 0:
        value = float(array)
        if np.isnan(value):
            return None
        return value
    return [_walk_floats(array[index]) for index in range(array.shape[0])]


def _bool_array_to_json(array: np.ndarray) -> list[Any]:
    values = np.asarray(array, dtype=bool)
    if values.ndim == 1:
        return [bool(value) for value in values]
    return [_bool_array_to_json(values[index]) for index in range(values.shape[0])]


def _json_to_array(payload: Any, dtype: type) -> np.ndarray:
    if dtype is bool:
        return np.asarray(payload, dtype=bool)
    return np.asarray(_none_to_nan(payload), dtype=float)


def _none_to_nan(payload: Any) -> Any:
    if payload is None:
        return np.nan
    if isinstance(payload, list):
        return [_none_to_nan(item) for item in payload]
    return payload


def _check_array_layout(
    name: str,
    frame_ids: list[int],
    query_ids: list[str],
    trajectories: np.ndarray,
    second: np.ndarray,
) -> None:
    if list(frame_ids) != sorted(set(frame_ids)):
        raise ValueError(f"{name} frame_ids must be strictly increasing")
    if len(query_ids) != len(set(query_ids)):
        raise ValueError(f"{name} query ids must be unique")
    expected = (len(frame_ids), len(query_ids), 3)
    if tuple(trajectories.shape) != expected:
        raise ValueError(f"{name} trajectories shape {trajectories.shape} != {expected}")
    if tuple(second.shape) != expected[:2]:
        raise ValueError(f"{name} per-frame array shape {second.shape} != {expected[:2]}")


def load_paired_record(path: Path | str) -> PairedRecord:
    """Load a paired record. Branch paths are relative to the paired file."""

    source = Path(path)
    raw = load_json(source)
    payload = dict(raw)
    payload["branch_48"] = _resolve_branch(raw["branch_48"], source.parent)
    payload["branch_64"] = _resolve_branch(raw["branch_64"], source.parent)
    return PairedRecord.from_dict(payload)


def load_triple_record(path: Path | str) -> TripleRecord:
    """Load three branch objects/paths, resolving paths relative to this file."""
    source = Path(path)
    payload = dict(load_json(source))
    for length in lengths_for_version(payload["triple_version"]):
        payload[f"branch_{length}"] = _resolve_branch(payload[f"branch_{length}"], source.parent)
    return TripleRecord.from_dict(payload)


def _resolve_branch(raw: Any, base: Path) -> Any:
    if isinstance(raw, str):
        return load_json(base / raw)
    if isinstance(raw, dict) and "path" in raw and "trajectories_global" not in raw:
        return load_json(base / str(raw["path"]))
    return raw


def _load_branch(raw: Any) -> ChunkResult:
    if isinstance(raw, str):
        return ChunkResult.from_dict(load_json(raw))
    if isinstance(raw, dict) and "path" in raw and "trajectories_global" not in raw:
        return ChunkResult.from_dict(load_json(raw["path"]))
    if isinstance(raw, dict):
        return ChunkResult.from_dict(raw)
    raise ValueError("a branch is a chunk result or a path to one")
