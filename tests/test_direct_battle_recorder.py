import argparse
import json

import pytest

from scripts.index_direct_battle import index_session, prior_observation
from src.cv_bridge.direct_reader import EvidenceJournal, run


def observation(sequence, time, kind='hud_snapshot_candidate', payload=None):
    return {'sequence': sequence, 'host_monotonic_ns': time, 'kind': kind,
            'payload': payload or {}}


def test_index_never_pairs_future_data_or_stale_data():
    past = observation(1, 100)
    future = observation(2, 300)
    assert prior_observation([past, future], 200, 150) is past
    assert prior_observation([past], 251, 150) is None


def test_unavailable_breaks_previous_valid_pairing():
    assert prior_observation([observation(1, 100), observation(2, 150, 'hud_unavailable')], 160, 100) is None


def test_combined_journal_keeps_both_readiness_sources(tmp_path):
    journal = EvidenceJournal(tmp_path / 'events.jsonl')
    for sequence, source in enumerate(['ui_text', 'HUD-owned labels'], 1):
        journal.on_message({'type': 'send', 'payload': {'sequence': sequence, 'kind': 'ready', 'source': source}}, None)
    assert set(journal.ready_sources) == {'ui_text', 'HUD-owned labels'}
    assert not journal.failed
    journal.close()


def test_index_flags_later_integrity_failure_for_whole_recording(tmp_path):
    session = tmp_path / 'session'; session.mkdir()
    rows = [observation(1, 100, 'ui_text_snapshot', {'texts': []}),
            observation(2, 300, 'reference_frame', {'file': 'frames/1.png', 'capture_started_ns': 200, 'capture_finished_ns': 290}),
            observation(4, 400, 'finished', {'failed': False})]
    (session / 'events.jsonl').write_text('\n'.join(map(json.dumps, rows)))
    result = index_session(session, tmp_path / 'index.jsonl')
    assert result['integrity_failed'] and result['finished']
    frame = json.loads((tmp_path / 'index.jsonl').read_text())
    assert frame['source_sequences']['text'] == 1
    assert frame['hud'] is None and not frame['atomic']


@pytest.mark.parametrize('seconds,mode', [(4 * 60 * 60 + 1, 'memory-battle'), (901, 'memory-hud')])
def test_duration_bounds_fail_before_adb(seconds, mode):
    with pytest.raises(ValueError, match='seconds'):
        run(argparse.Namespace(seconds=seconds, mode=mode))
