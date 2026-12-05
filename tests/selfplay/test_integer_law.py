"""Exact integer partitions, not synthetic battle-frequency samples."""
import copy
from fractions import Fraction
import pytest
from src.doubles.selfplay.integer_law import N,WIDTHS,bins,verify_partition,success_count,reachability
@pytest.mark.parametrize('width',WIDTHS)
def test_complete_disjoint_integer_partition(width):
    rows=bins(width);assert verify_partition(width,rows)==N
    for row in rows:
        for word in (row['lower'],row['upper']-1):assert word*width//N==row['value']
        if row['lower']:assert (row['lower']-1)*width//N==row['value']-1
        if row['upper']<N:assert row['upper']*width//N==row['value']+1
@pytest.mark.parametrize('width',[0,-1,True,1.0,730,None])
def test_invalid_denominators_reject(width):
    with pytest.raises(ValueError):bins(width)
def test_shifted_boundary_and_gap_reject():
    rows=bins(729);rows[3]['lower']+=1
    with pytest.raises(ValueError):verify_partition(729,rows)
@pytest.mark.parametrize('num,den',[(True,3),(-1,3),(4,3),(1,0),(1,1.5)])
def test_invalid_coin_ratios_reject(num,den):
    with pytest.raises(ValueError):success_count(num,den)
def test_exact_nondivisible_mass_is_not_rounded_to_one_third():
    assert Fraction(success_count(1,3),N)>Fraction(1,3)
    assert success_count(0,100)==0 and success_count(100,100)==N
def test_rare_counter_chain_has_no_false_empirical_pass():
    rows=reachability();p=Fraction(*rows[-1]['uninterrupted_sequence_reach_probability'])
    assert abs(float(p)-1/14348907)<1e-12
    assert rows[-1]['nominal_sequences_for_64_eligible']>900_000_000
    assert 'not a Gen5 IID' in rows[-1]['assumption']
def test_law_entry_rejects_regulation_drift_before_output(monkeypatch,tmp_path):
    from types import SimpleNamespace
    from pathlib import Path
    from scripts import check_selfplay_integer_law as tool
    monkeypatch.setattr(tool,'REGULATION',SimpleNamespace(doubles_format='different-format'))
    out=tmp_path/'not-created'
    with pytest.raises(ValueError,match='Current regulation'):
        tool.check(out,Path('tmp/selfplay-p3w-build-01/build-manifest.json'))
    assert not out.exists()
