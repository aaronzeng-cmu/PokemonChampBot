"""Supplied clear-kernel postconditions, clone ownership and source bindings."""
import json
from pathlib import Path
import pytest
from src.doubles.selfplay.flinch_lifetime import fixtures,source_sites
ROOT=Path(__file__).resolve().parents[2]
def test_matrix_covers_each_exact_set_and_clear_kind():
    rows=fixtures();assert len(rows)==288 and len({r['id'] for r in rows})==288
    assert {r['uid'] for r in rows}==set(range(12))
    assert {r['operation'] for r in rows}=={'faint','switch'}
@pytest.mark.parametrize('status,operation',[(s,op) for s in (0,2,6) for op in ('switch','faint')])
def test_native_original_clear_matrix(status,operation):
    p=ROOT/'tmp/selfplay-p3ab-lifetime-01';native=json.loads((p/'native.json').read_text());original=json.loads((p/'original.json').read_text());rows=fixtures();assert native==original
    selected=[r for row,r in zip(rows,native,strict=True) if row['status']==status and row['operation']==operation];assert len(selected)==48
    for r in selected:
        before,after=r['stages'];assert not after['flinch'] and not after['flinch_volatile'] and after['volatile_count']==0 and after['stages']==[0]*7
        assert all(before[k]==after[k] for k in ('hp','status','pp','actions')) and after['words']==[] and after['cursor']==[1,2,3,4]
def test_frozen_lifetime_sites_are_still_exact():
    b=json.loads((ROOT/'tmp/selfplay-p3aa-build-02/build-manifest.json').read_text());result=source_sites(b)
    assert result==json.loads((ROOT/'tmp/selfplay-p3ab-lifetime-01/source-sites.json').read_text())
    assert len(result['sites'])==11 and any(r['role']=='resolved faint clear' for r in result['sites'])
