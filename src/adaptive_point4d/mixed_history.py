"""Annotation-free, versioned prefix schedules and exact collection call plans."""
from __future__ import annotations

import hashlib
import json

from adaptive_point4d.contracts import SIX_WAY_LENGTHS

GENERATOR = "sha256-indexed-rejection-v1"


def prefix_schedule(sequence_id, policy, frame_count, seed=20261129):
    if policy not in ("fixed32", "fixed48", "fixed64", "seeded"):
        raise ValueError("unknown prefix policy")
    if type(seed) is not int or type(frame_count) is not int or frame_count < 48:
        raise ValueError("integer seed and at least 48 frames required")
    lengths, end, index = [48], 47, 0
    while True:
        if policy == "seeded":
            # Rejection sampling avoids modulo bias; stable across Python/NumPy versions.
            nonce = 0
            while True:
                key = json.dumps([GENERATOR, seed, sequence_id, index, nonce], separators=(",", ":"))
                value = int.from_bytes(hashlib.sha256(key.encode()).digest(), "big")
                limit = (2**256 // 6) * 6
                if value < limit:
                    length = SIX_WAY_LENGTHS[value % 6]
                    break
                nonce += 1
        else:
            length = int(policy[5:])
        if end - 7 + length > frame_count:
            break
        lengths.append(length)
        end += length - 8
        index += 1
    return lengths


def validate_prefix_lengths(lengths):
    if (not isinstance(lengths, (list, tuple)) or not lengths or lengths[0] != 48
            or any(type(n) is not int or n not in SIX_WAY_LENGTHS for n in lengths)):
        raise ValueError("prefix lengths must start with 48 and use the six-length menu")
    return list(lengths)


def prefix_end(lengths):
    lengths = validate_prefix_lengths(lengths)
    return 47 + sum(n - 8 for n in lengths[1:])


def branch_calls(end, frame_count):
    """Full candidate once, then fixed48; only final continuation may truncate."""
    start = end - 7
    if start + 128 > frame_count:
        raise ValueError("full longest candidate does not fit")
    result = {}
    for length in SIX_WAY_LENGTHS:
        windows = [{"start": start, "end": start + length - 1, "length": length,
                    "role": "candidate", "terminal": False}]
        last = windows[-1]["end"]
        while last < frame_count - 1:
            begin = last - 7
            stop = min(begin + 48, frame_count) - 1
            windows.append({"start": begin, "end": stop, "length": stop - begin + 1,
                            "role": "continuation", "terminal": stop - begin + 1 < 48})
            last = stop
        result[str(length)] = windows
    return result


def declare_history(sequence_id, frame_count, policy, *, seed=20261129,
                    targets=(200, 400, 600, 800), source_offset=0):
    schedule = prefix_schedule(sequence_id, policy, frame_count, seed)
    states, end = [], 47
    for count, length in enumerate(schedule, 1):
        if count > 1:
            end += length - 8
        states.append((count, end))
    jobs, rejected, used = [], [], set()
    for target in targets:
        if type(target) is not int or target < 0:
            raise ValueError("elapsed targets must be nonnegative integers")
        selected = next(((count, end) for count, end in states if count >= 3 and end + 1 >= target), None)
        reason = None
        if selected is None:
            reason = "no_accepted_state_at_target"
        else:
            count, end = selected
            if end - 7 + 128 > frame_count:
                reason = "full_longest_candidate_does_not_fit"
            elif end in used:
                reason = "duplicate_achieved_state"
        if reason:
            rejected.append({"target": target, "reason": reason})
            continue
        used.add(end)
        calls = branch_calls(end, frame_count)
        jobs.append({"target": target, "prefix_lengths": schedule[:count],
                     "model_prefix_end": end, "source_prefix_end": source_offset + end,
                     "first_unprocessed_model_index": end + 1,
                     "candidate_model_start": end - 7,
                     "all_new_model_start": end + 1, "legacy_delayed_model_start": end - 7 + 128,
                     "source_candidate_start": source_offset + end - 7,
                     "source_all_new_start": source_offset + end + 1,
                     "model_endpoint": frame_count - 1, "source_endpoint": source_offset + frame_count - 1,
                     "branch_calls": calls, "candidate_calls": 6,
                     "continuation_calls": sum(len(v)-1 for v in calls.values()),
                     "prefix_replay_calls": count})
    return {"schema_version": 1, "sequence_id": sequence_id, "policy": policy,
            "seed": seed, "generator": GENERATOR, "actual_length_sequence": schedule,
            "frame_count": frame_count, "source_offset": source_offset, "sampling_stride": 1,
            "elapsed_convention": "first_unprocessed_model_index >= target; zero-based model timeline",
            "duplicates": "retain first target only; no outcome-based replacement",
            "prefix_execution": "deterministic replay per job; charged per job, no cache assumed",
            "jobs": jobs, "ineligible_targets": rejected, "measured": False}
