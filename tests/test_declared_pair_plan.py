"""Ensure the committed experiment declaration is accepted by the actual CLI parser."""
import importlib.util
from pathlib import Path


def test_committed_robot_plan_matches_batch_parser(tmp_path):
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("batch_plan_check", root / "scripts/collect_pair_batch.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = tmp_path / "configs"
    inputs = tmp_path / "data/prepared/r4-200-pilot"
    config.mkdir(); inputs.mkdir(parents=True)
    for filename in ["runner_manifest.json", "sequence_manifest.json"]:
        (inputs / filename).write_text("{}\n")
    plan = config / "paired-r4-200-pilot.json"
    plan.write_bytes((root / "configs/paired-r4-200-pilot.json").read_bytes())
    loaded = module.load_plan(plan, 3)
    assert [x["prefix_chunks"] for x in loaded["pairs"]] == [1, 2, 3]
    assert [x["scoring_start_frame"] for x in loaded["pairs"]] == [88, 128, 168]
    assert {x["endpoint_frame"] for x in loaded["pairs"]} == {199}
