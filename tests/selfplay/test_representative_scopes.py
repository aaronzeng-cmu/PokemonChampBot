"""The paired configuration phases must not claim to include shared preflight."""
from pathlib import Path
import json,importlib.util
import pytest
import scripts.review_gated_selfplay_representative_scopes as F
from src.doubles.selfplay.provenance import digest

_spec=importlib.util.spec_from_file_location('representative_test_helpers',F.ROOT/'tests/selfplay/test_representative_benchmark.py')
old_tests=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(old_tests)


def test_scope_labels_cover_shared_preflight_and_both_configurations():
    assert 'EACH' in F.TIMING_PROTOCOL['preparation']
    assert 'EACH' in F.TIMING_PROTOCOL['orchestration_through_verification']
    assert 'not per-configuration' in F.TIMING_PROTOCOL['shared_outer_preflight']
    assert 'BOTH' in F.TIMING_PROTOCOL['complete_command']


@pytest.mark.parametrize('seconds',[5.,20.,80.])
def test_real_scoped_orchestration_keeps_host_and_per_configuration_audit_costs(tmp_path,monkeypatch,seconds):
    monkeypatch.setattr(old_tests,'F',F)
    m,t=old_tests.exercise(tmp_path,monkeypatch,audit_seconds=seconds)
    assert m['schema']=='reviewed-representative-eight-game-benchmark-result-v1'
    assert t['timing_protocol']==F.TIMING_PROTOCOL
    assert t['host_group_seconds']==60. and t['post_run_audit_seconds']==seconds*4
    assert t['orchestration_through_verification_seconds']==60.+seconds*4
    assert m['speedup_two_over_four']==100./60.
    two=json.loads((tmp_path/'mock-run/lanes-2/timing.json').read_text())
    assert two['orchestration_through_verification_seconds']==100.+seconds


@pytest.mark.parametrize('failure',['host','missing-both-samples','trajectory'])
def test_scoped_revision_preserves_failure_rejection(tmp_path,monkeypatch,failure):
    monkeypatch.setattr(old_tests,'F',F)
    with pytest.raises(ValueError):old_tests.exercise(tmp_path,monkeypatch,failure=failure)
    assert not (tmp_path/'mock-run/run-manifest.json').exists()


def test_old_representative_acceptance_cannot_authorize_scoped_revision(monkeypatch):
    p=old_tests.proposal();p.update(schema=F.PROPOSAL_SCHEMA,timing_protocol=F.TIMING_PROTOCOL,
        timing_protocol_digest=digest(F.TIMING_PROTOCOL))
    r=old_tests.approval();r.update(timing_protocol_digest=digest(F.TIMING_PROTOCOL))
    monkeypatch.setattr(F,'verify_manifest',lambda path:p if str(path)=='proposal' else r)
    monkeypatch.setattr(F,'source_guard',lambda p:None)
    monkeypatch.setattr(F,'binding',lambda p:{'path':'proposal','sha256':'MOCK'})
    with pytest.raises(ValueError,match='does not authorize'):F.require_review(Path('proposal'),Path('mock-review'))
