"""Offline integrity tests. These do not pretend to validate device layouts."""
import json
import struct
from pathlib import Path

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


def test_compact_journal_stores_observations_not_raw_dumps(tmp_path):
    journal = EvidenceJournal(tmp_path / "events.jsonl", compact_journal=True)
    journal.on_message(send(
        1, "ui_text_snapshot",
        texts=[{"object": "0x1", "text": "Protect", "ageMs": 4}],
        trackedObjects=1,
        omittedStaleObjects=0,
        snapshotIntervalMs=1000,
        atomic=False,
    ), None)
    journal.on_message(send(
        2, "battle_ui_graph_candidate",
        nodes=[
            {"object": "move", "type": "PKB.Battle.UserInterface.BattleMoveBtn",
             "fields": {"Move.Name": {"reference": {"object": "text"}},
                        "Move._index": {"value": 1}}},
            {"object": "text", "type": "PKB.MessageStudio.MSText",
             "text": {"text": "Protect"}},
        ],
        truncated=False,
    ), None)
    journal.close()
    rows = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    snapshot, graph = rows
    assert snapshot["payload"]["texts_omitted"] is True
    assert snapshot["payload"]["text_count"] == 1
    assert "texts" not in snapshot["payload"]
    assert graph["payload"]["payload_form"] == "observation"
    assert "nodes" not in graph["payload"]
    assert graph["payload"]["moves"][0]["name"] == "Protect"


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
    assert '<HistoryContainer>k__BackingField' in CAPTURE_FIELDS['PKB.Battle.UserInterface.BattleUIHub']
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
    assert CAPTURE_FIELDS['PKB.Battle.UserInterface.HeadUpDisplayManager'] == [
        '_playerheadUpDisplayItems']
    assert '_infomationSub' in CAPTURE_FIELDS['PKB.Battle.UserInterface.SubAnnounceManager']
    assert 'PokemonIcon' not in CAPTURE_FIELDS['PKB.Battle.UserInterface.SubAnnounceItem']
    assert '.PokemonIcon' not in CAPTURE_FIELDS
    assert '_titleText' in CAPTURE_FIELDS['PKB.Battle.UserInterface.InfomationSub']
    assert '_contentArray' in CAPTURE_FIELDS['PKB.Battle.UserInterface.ContentSelectModule`1']
    assert CAPTURE_FIELDS['System.Collections.Generic.Dictionary`2'] == [
        '_entries', '_count', '_freeCount', '_version']
    assert 'LifeSpanTurn' in CAPTURE_FIELDS['.EffectData']
    assert 'SourcePokemonData' in CAPTURE_FIELDS['.EffectData']
    assert '<FieldEffectManagement>k__BackingField' in CAPTURE_FIELDS['.PokemonData']
    assert '<IsSubstitute>k__BackingField' in CAPTURE_FIELDS['.PokemonData']
    assert '<IsPokeIllusion>k__BackingField' in CAPTURE_FIELDS['.PokemonData']
    assert 'IsEnterField' in CAPTURE_FIELDS['.PokemonData']
    assert '<GameElapsedTurns>k__BackingField' in CAPTURE_FIELDS['.WorldData']
    assert '_listTeamData' in CAPTURE_FIELDS['PKB.Battle.BattleUserData']
    assert '_arrayPoke' in CAPTURE_FIELDS['.TeamData']
    assert '<RegistedPokemon>k__BackingField' in CAPTURE_FIELDS['.PositionData']
    source = Path('src/cv_bridge/direct_reader_memory.js').read_text(encoding='utf-8')
    start = source.index('const playerPokemonReference =')
    allowlist = source[start:source.index('field.reference = reference', start)]
    assert 'ChangeOverView' in allowlist
    assert 'HeadUpDisplayItem' in allowlist
    # Opponent PokemonData must stay opaque unless a later reviewed path proves
    # player ownership. EffectList._poke and enemy HUD can name foes.
    assert 'EffectList' not in allowlist
    assert 'SourcePokemonData' not in allowlist
    assert '_enemyheadUpDisplayItems' not in allowlist
    assert 'BattleInfomationItem' not in allowlist
    assert 'pokemon_icon_decode_unavailable' not in source
    assert 'pokemonIconCandidate:' not in source
    assert 'pokemonIconRawCandidate:' not in source


def test_popup_icon_field_is_a_reviewed_render_reference_not_native_identity():
    evidence = json.loads(Path(
        'tests/fixtures/direct_reader/popup_icon_field_disproof_v1.json'
    ).read_text(encoding='utf-8'))
    assert evidence['runtime_field']['il2cpp_type_code'] == 18
    assert evidence['runtime_field']['referenced_runtime_type'] == 'UnityEngine.UI.Image'
    assert evidence['similarly_named_metadata_type']['reachable_from_subannounceitem_field'] is False
    assert evidence['conclusion']['popup_form_gender_path'] == 'disproved'
    assert evidence['conclusion']['promotion'] is False


def test_installed_metadata_contains_native_battle_types_when_fixture_is_available():
    from pathlib import Path
    path = Path('vendor/direct_reader/global-metadata.dat')
    if not path.exists():
        pytest.skip('installed-game metadata fixture is available only after a passive device pull')
    metadata = inspect_metadata(path)
    names = {(row['namespace'], row['name']) for row in metadata['types']}
    assert ('', 'PokemonData') in names and ('', 'MoveSlotData') in names
    assert ('PKBUI.CommonUI', 'ContextMenu') in names
    assert ('PKB.Battle.UserInterface', 'InfomationSub') in names
    assert ('System.Collections.Generic', 'Dictionary`2') in names
    assert ('', 'EffectData') in names
    teams = [row for row in metadata['types'] if row['name'] == 'TeamData']
    assert len(teams) == 1
    assert any(entry['name'] == '_arrayPoke' for entry in teams[0]['fields'])
    effects = [row for row in metadata['types'] if row['name'] == 'EffectData' and row['namespace'] == '']
    assert len(effects) == 1
    assert any(entry['name'] == 'LifeSpanTurn' for entry in effects[0]['fields'])
    popup_items = [row for row in metadata['types']
                   if row['name'] == 'SubAnnounceItem'
                   and row['namespace'] == 'PKB.Battle.UserInterface']
    assert len(popup_items) == 1
    assert any(entry['name'] == 'PokemonIcon' for entry in popup_items[0]['fields'])
    positions = [row for row in metadata['types'] if row['name'] == 'PositionData']
    assert len(positions) == 1
    assert any(entry['name'] == '<RegistedPokemon>k__BackingField' for entry in positions[0]['fields'])
    worlds = [row for row in metadata['types'] if row['name'] == 'WorldData']
    field_sets = [{entry['name'] for entry in row['fields']} for row in worlds]
    assert any(
        '<CurrentWeatherIifeSpanTurn>k__BackingField' in names
        and '<CurrentWeatherElapsedTurn>k__BackingField' in names
        and '<GameElapsedTurns>k__BackingField' in names
        for names in field_sets
    )


def test_battle_value_type_arrays_are_not_treated_as_managed_references():
    from pathlib import Path
    # This contract belongs to the checked-in probe source and does not require
    # an installed-game metadata fixture merely to inspect the reader branch.
    source = Path('src/cv_bridge/direct_reader_memory.js').read_text(encoding='utf-8')
    assert 'node.valueElements = Array.from' in source
    assert '["SelectPosition", "SelectErrorCode"].includes(elementName)' in source
    assert 'elementName === "SelectPosition" ? 4 : 1' in source
    assert 'capturePolicy: "focused_ui_native_v4"' in source
    assert 'capturePolicy: "focused_world_native_v1"' in source
    assert 'battle_user_candidates_implausible' in source
    assert 'battle_user_candidates_ambiguous' in source
    assert 'world_root_pending' in source
    assert 'owned_local_user' in source
    assert 'filteredInstanceCount' in source
    assert 'game_elapsed_turns' in source
    assert 'keepLastUniqueRoot' in source
    assert 'last_unique_still_alive' in source
    assert 'battle_world_graph_root_retained' in source
    assert 'owned_pointer_moved' in source
    assert 'battle_world_graph_root_invalidated' in source
    assert 'ownedPokemonArrays' in source
    assert 'IsLocalPlayer' in source


def test_existing_journal_is_never_overwritten(tmp_path):
    path = tmp_path / "events.jsonl"
    path.write_text("original")
    with pytest.raises(FileExistsError):
        EvidenceJournal(path)
    assert path.read_text() == "original"


def test_reinstalled_build_cannot_use_old_metadata():
    old = REVIEWED_BUILDS['1.1.5', '3191']
    mid = REVIEWED_BUILDS['1.2.0', '3762']
    new = REVIEWED_BUILDS['1.2.1', '3796']
    assert validate_build_metadata('1.2.1', '3796', new) == new
    with pytest.raises(ValueError, match='does not match'):
        validate_build_metadata('1.2.1', '3796', mid)
    with pytest.raises(ValueError, match='Unreviewed'):
        validate_build_metadata('1.2.1', '3762', old)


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
