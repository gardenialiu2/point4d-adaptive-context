"""Incomplete synthetic preparation must never trigger GPU readiness."""
import importlib.util
import json
from pathlib import Path
import pytest
spec=importlib.util.spec_from_file_location('freeze_cohort',Path(__file__).resolve().parents[1]/'scripts/freeze_scheduler_cohort.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def test_incomplete_preparation_is_not_ready(tmp_path,monkeypatch):
    (tmp_path/'train-progress.json').write_text(json.dumps({'status':'incomplete_cohort','selected':[]}))
    monkeypatch.setattr(module,'load_inputs',lambda *a:pytest.fail('incomplete cohort must stop first'))
    with pytest.raises(ValueError,match='complete score-blind'):module.freeze(tmp_path,tmp_path/'outputs')
