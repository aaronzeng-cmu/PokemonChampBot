"""Offline integrity tests. These do not pretend to validate device layouts."""
import json
import struct

import pytest

from src.cv_bridge.direct_reader import EvidenceJournal, build_source
from src.cv_bridge.direct_reader import REVIEWED_BUILDS, validate_build_metadata
from src.cv_bridge.il2cpp_metadata import Metadata31, inspect_metadata


def send(sequence, kind="ui_text_candidate", **payload):
    return {"type": "send", "payload": {"sequence": sequence, "kind": kind, **payload}}


def test_missing_evidence_stays_failed_after_ready(tmp_path):
    journal = EvidenceJournal(tmp_path / "events.jsonl")
    journal.on_message(send(1, text="The opposing Incineroar used Parting Shot!"), None)
    journal.on_message(send(3, "ready", commandReadiness="unverified"), None)
    assert journal.failed and journal.ready
    assert journal.capabilities["commandReadiness"] == "unverified"
    journal.close()
    records = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    assert [row["kind"] for row in records] == ["ui_text_candidate", "sequence_gap", "ready"]
    assert [row["sequence"] for row in records] == [1, 2, 3]
    assert records[1]["payload"] == {"expected": 2, "actual": 3}


@pytest.mark.parametrize("message,data", [
    ({"type": "error", "description": "access violation"}, None),
    (send(1), b"unexpected memory dump"),
    (send(True), None),
    ({"type": "send", "payload": "bad"}, None),
    (send(1, "overflow"), None),
])
def test_invalid_transport_or_overflow_fails_closed(tmp_path, message, data):
    journal = EvidenceJournal(tmp_path / "events.jsonl")
    journal.on_message(message, data)
    assert journal.failed
    journal.close()


def test_same_text_is_not_silently_deduplicated(tmp_path):
    journal = EvidenceJournal(tmp_path / "events.jsonl")
    for n in (1, 2):
        journal.on_message(send(n, text="Protect", object="one", visibility="unverified"), None)
    assert journal.counts["ui_text_candidate"] == 2
    assert not journal.failed
    journal.close()


def minimal_metadata():
    data = bytearray(256)
    struct.pack_into("<II", data, 0, 0xFAB11BAF, 31)
    for index in (2, 5, 11, 19):
        struct.pack_into("<II", data, 8 + index * 8, 256, 0)
    return data


@pytest.mark.parametrize("data", [b"", b"\0" * 256])
def test_metadata_rejects_missing_header_or_other_version(data):
    with pytest.raises(ValueError):
        Metadata31(data)


def test_metadata_rejects_truncated_section():
    data = minimal_metadata()
    struct.pack_into("<II", data, 8 + 19 * 8, 252, 88)
    with pytest.raises(ValueError, match="section"):
        Metadata31(data)


def test_metadata_rejects_incorrect_record_stride():
    data = minimal_metadata()
    struct.pack_into("<II", data, 8 + 19 * 8, 176, 79)
    with pytest.raises(ValueError, match="section"):
        Metadata31(data)


def test_metadata_rejects_unterminated_string():
    data = minimal_metadata() + b"String"
    struct.pack_into("<II", data, 8 + 2 * 8, 256, 6)
    with pytest.raises(ValueError, match="Unterminated"):
        Metadata31(data).string(0)


def test_memory_probe_does_not_load_il2cpp_bridge(tmp_path):
    source = build_source("memory-text", tmp_path / "missing.js", 100)
    assert '"mode": "memory-text"' in source
    assert source.index('READER_CONFIG.mode === "memory-text"') < source.index("Il2Cpp.perform")


def test_capture_policy_includes_bounded_native_paths():
    from pathlib import Path
    from src.cv_bridge.direct_ui_policy import CAPTURE_FIELDS
    assert 'PKB.Battle.UserInterface.HistoryContentHp' in CAPTURE_FIELDS
    assert '<CanMega>k__BackingField' in CAPTURE_FIELDS['.PokemonData']
    assert '<IsLock>k__BackingField' in CAPTURE_FIELDS['.MoveSlotData']
    assert CAPTURE_FIELDS['.MegaSelectProcessor'] == ['_pokemon']
    assert CAPTURE_FIELDS['.PokePlateSelectProcessor'] == ['_pokemon']
    assert CAPTURE_FIELDS['PKB.Battle.SelectErrorCode'] == []
    assert '_changeOverView' in CAPTURE_FIELDS['PKB.Battle.UserInterface.ChangePokemonManager']
    assert '_contextMenu' in CAPTURE_FIELDS['PKB.Battle.UserInterface.ChangePokemonManager']
    assert '_isInputEnabled' in CAPTURE_FIELDS['PKBUI.CommonUI.ContextMenu']
    assert CAPTURE_FIELDS['PKB.Battle.UserInterface.ChangeOverView'] == [
        '<IsOpen>k__BackingField', '_pokemon']
    source = Path('src/cv_bridge/direct_reader_memory.js').read_text(encoding='utf-8')
    start = source.index('const playerPokemonReference =')
    allowlist = source[start:source.index('field.reference = reference', start)]
    assert 'ChangeOverView' in allowlist
    # Opponent PokemonData must stay opaque unless a later reviewed path proves
    # player ownership. EffectList._poke and enemy HUD can name foes.
    assert 'EffectList' not in allowlist
    assert '_enemyheadUpDisplayItems' not in allowlist


def test_installed_metadata_contains_native_battle_types_when_fixture_is_available():
    from pathlib import Path
    path = Path('tmp/direct_reader/global-metadata.dat')
    if not path.exists():
        pytest.skip('installed-game metadata fixture is available only after a passive device pull')
    metadata = inspect_metadata(path)
    names = {(row['namespace'], row['name']) for row in metadata['types']}
    assert ('', 'PokemonData') in names and ('', 'MoveSlotData') in names
    assert ('PKBUI.CommonUI', 'ContextMenu') in names


def test_battle_value_type_arrays_are_not_treated_as_managed_references():
    from pathlib import Path
    # This contract belongs to the checked-in probe source and does not require
    # an installed-game metadata fixture merely to inspect the reader branch.
    source = Path('src/cv_bridge/direct_reader_memory.js').read_text(encoding='utf-8')
    assert 'node.valueElements = Array.from' in source
    assert '["SelectPosition", "SelectErrorCode"].includes(elementName)' in source
    assert 'elementName === "SelectPosition" ? 4 : 1' in source
    assert 'capturePolicy: "focused_ui_native_v4"' in source


def test_existing_journal_is_never_overwritten(tmp_path):
    path = tmp_path / "events.jsonl"
    path.write_text("original")
    with pytest.raises(FileExistsError):
        EvidenceJournal(path)
    assert path.read_text() == "original"


def test_reinstalled_build_cannot_use_old_metadata():
    old = REVIEWED_BUILDS['1.1.5', '3191']
    new = REVIEWED_BUILDS['1.2.0', '3762']
    assert validate_build_metadata('1.2.0', '3762', new) == new
    with pytest.raises(ValueError, match='does not match'):
        validate_build_metadata('1.2.0', '3762', old)
    with pytest.raises(ValueError, match='Unreviewed'):
        validate_build_metadata('1.2.0', '3191', old)


def test_subtitle_cleanup_preserves_content_and_unknown_markup():
    from scripts.summarize_direct_reader import plain_text
    assert plain_text('<voffset=1em><size=40%>\u200b</size></voffset>Milotic fainted!') == 'Milotic fainted!'
    assert plain_text('HP < 50%; <unknown>text</unknown>') == 'HP < 50%; <unknown>text</unknown>'


def test_signal_sample_cannot_span_unavailable_state(tmp_path):
    from scripts.summarize_direct_reader import summarize
    capture, signals = tmp_path / 'capture', tmp_path / 'signals'
    capture.mkdir()
    signals.mkdir()
    frame = {'kind': 'reference_frame', 'payload': {'capture_started_ns': 900_000_000,
             'capture_finished_ns': 950_000_000, 'file': 'frame.png'}}
    (capture / 'events.jsonl').write_text(json.dumps(frame) + '\n')
    manager = {'animationPlaying': False, 'controllerActive': True}
    rows = [
        {'kind': 'command_signal_candidate', 'host_monotonic_ns': 0,
         'payload': {'top': manager, 'moves': manager}},
        {'kind': 'command_signal_unavailable', 'host_monotonic_ns': 500_000_000},
        {'kind': 'command_signal_candidate', 'host_monotonic_ns': 2_000_000_000,
         'payload': {'top': manager, 'moves': manager}},
    ]
    (signals / 'events.jsonl').write_text('\n'.join(map(json.dumps, rows)))
    assert summarize(capture, signals)['command_samples'] == []
