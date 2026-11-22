"""Adapter to the inspected, pinned upstream fixed tracker; CUDA runs only."""

import hashlib
import importlib
from pathlib import Path
import subprocess
import sys
import time
import uuid
from unittest.mock import patch


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def actual_gpu_uuid(properties):
    """Normalize a UUID reported by CUDA; absence remains unknown, never invented."""
    value = getattr(properties, 'uuid', None)
    if isinstance(value, bytes) and len(value) == 16:
        return 'GPU-' + str(uuid.UUID(bytes=value))
    if value is None:
        return None
    text = str(value)
    try:
        return 'GPU-' + str(uuid.UUID(text[4:] if text.startswith('GPU-') else text))
    except (ValueError, AttributeError):
        return None


def load_frozen(upstream_root, checkpoint_path, lock):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable. Run on Thunder; --dry-run checks inputs locally.")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("This baseline requires a bf16-capable CUDA GPU")
    root, checkpoint = Path(upstream_root).resolve(), Path(checkpoint_path).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if revision != lock["commit"]:
        raise RuntimeError(f"Expected upstream {lock['commit']}, found {revision}")
    dirty = subprocess.check_output(
        ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"], text=True)
    if dirty.strip():
        raise RuntimeError("Upstream has tracked changes; use a clean pinned checkout")
    if "point4d" in sys.modules:
        raise RuntimeError("Point4D already imported; start a fresh process for provenance verification")
    sys.path.insert(0, str(root))
    loader = importlib.import_module("point4d.loader")
    if not Path(loader.__file__).resolve().is_relative_to(root):
        raise RuntimeError("Imported Point4D from outside the specified checkout")
    # Reuse upstream construction, while treating incompatible checkpoint keys as errors.
    model = loader.build_model(str(root / lock["model_config"]))
    checkpoint_hash = file_sha256(checkpoint)
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if isinstance(weights, dict):
        weights = weights.get("model", weights.get("state_dict", weights))
    if not weights:
        raise ValueError("Empty checkpoint")
    if all(key.startswith("module.") for key in weights):
        weights = {key[len("module."):]: value for key, value in weights.items()}
    mismatch = model.load_state_dict(weights, strict=False)
    missing = [key for key in mismatch.missing_keys
               if not key.endswith(("_resnet_mean", "_resnet_std"))]
    if missing or mismatch.unexpected_keys:
        raise RuntimeError(f"Checkpoint mismatch: missing={missing[:5]}, unexpected={mismatch.unexpected_keys[:5]}")
    del weights
    model.requires_grad_(False)
    model.eval()
    model.to("cuda")
    metadata = {
        "upstream_commit": revision, "checkpoint_sha256": checkpoint_hash,
        "checkpoint_file": checkpoint.name, "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
        "gpu_total_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        "precision": "upstream bf16 autocast", "frozen": True,
        "gpu_uuid": actual_gpu_uuid(torch.cuda.get_device_properties(0)),
        "backend_kind": "point4d_cuda",
    }
    return model, metadata


def run_fixed(model, images, query_uv, chunk_size, overlap):
    """Call unchanged upstream tracking, recording actual encoded windows.

    The temporary encode hook assumes this CLI runs one tracker at a time.
    FLOPs are explicitly unmeasured; runtime includes timing-hook synchronization.
    """
    import torch
    from point4d.inference import longtrack

    cfg = longtrack.LongTrackConfig(chunk_size=chunk_size, overlap=overlap,
                                   image_hw=tuple(images.shape[1:3]))
    original = longtrack._encode_chunk
    calls = []

    def encode(*args, **kwargs):
        frames = args[2] if len(args) > 2 else kwargs["frames"]
        torch.cuda.synchronize()
        started = time.perf_counter()
        result = original(*args, **kwargs)
        torch.cuda.synchronize()
        calls.append({"start": int(frames[0]), "end": int(frames[-1]),
                      "length": len(frames), "encode_seconds": time.perf_counter() - started})
        return result

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    with patch.object(longtrack, "_encode_chunk", encode):
        traj, confidence = longtrack.track_long_video(model, images, query_uv, cfg)
    torch.cuda.synchronize()
    costs = {
        "tracking_seconds": time.perf_counter() - started,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
        "encoded_frames": sum(call["length"] for call in calls),
        "handoff_count": max(len(calls) - 1, 0), "encoder_calls": calls,
        "flops": None, "flops_status": "not measured; frame counts are not FLOPs",
        "timing_notes": "Includes encode-hook synchronization; excludes loading and serialization."
    }
    return traj, confidence, costs
