from pathlib import Path
import pytest
from src.doubles.selfplay.diversity_allocation_repair import read_contract,reader_namespace,OLD,NEW,READER,ROOT


def test_exact_reader_delta_only():
    text=(ROOT/READER).read_text(encoding='utf-8');assert text.count(OLD)==1
    patched=text.replace(OLD,NEW);assert patched.replace(NEW,OLD)==text
    assert 'read_contract' in reader_namespace()


def test_actual_frozen_proposal_roundtrip_and_original_failure():
    from scripts.assess_selfplay_diversity_campaign import read_contract as original
    p=ROOT/'tmp/selfplay-p3ay-proposal-01/run-manifest.json'
    if not p.exists():pytest.skip('Frozen prospective package required')
    with pytest.raises(ValueError,match='Frozen balanced allocation changed'):original(p)
    c=read_contract(p);assert c['planned_games']==8192 and c['long_campaign_allowed'] is False
    assert c['four_lane_execution_allowed'] is False


def test_repair_keeps_four_lane_execution_closed(tmp_path):
    from src.doubles.selfplay.diversity_allocation_repair import benchmark
    with pytest.raises(ValueError,match='two-lane guard'):benchmark(tmp_path/'uncreated',Path('unused'),4)
    assert not (tmp_path/'uncreated').exists()
