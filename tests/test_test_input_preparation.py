"""Synthetic CPU guards; never download or score test data."""
import json
from pathlib import Path
import runpy
import sys
import pytest

SCRIPT = Path(__file__).resolve().parents[1]/'scripts/prepare_scheduler_cohort.py'

@pytest.mark.parametrize('families,message', [
    (None, 'explicit train/validation isolation plan'),
    ({'train':['animal12'], 'val':['other']}, 'overlaps'),
    ({'train':['other'], 'test':['held-out']}, 'family declaration required'),
])
def test_refuses_unisolated_test_preparation_before_download(tmp_path, monkeypatch, families, message):
    argv=[str(SCRIPT),'test','--data-root',str(tmp_path/'data'),'--prepared-root',str(tmp_path/'prepared')]
    if families is not None:
        plan=tmp_path/'plan.json';plan.write_text(json.dumps({'families':families}))
        argv+=['--isolation-plan',str(plan)]
    monkeypatch.setattr(sys,'argv',argv)
    monkeypatch.setattr('requests.get',lambda *a,**kw:pytest.fail('network must not be reached'))
    with pytest.raises(ValueError,match=message):runpy.run_path(str(SCRIPT),run_name='__main__')
    assert not (tmp_path/'data').exists()
