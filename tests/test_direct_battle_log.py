import gzip
import json

from src.battle_archive import validate_archive
from src.cv_bridge.direct_battle_log import (
    DirectBattleLogWriter,
    export_journal,
    protocol_line,
)
from src.cv_bridge.direct_reader import EvidenceJournal
from config.regulation import REGULATION


def test_protocol_line_covers_weather_protect_and_taunt():
    assert protocol_line({"type": "weather", "weather": "sunnyday"}) == "|-weather|sunnyday"
    assert protocol_line({
        "type": "protect",
        "target": "golisopod",
        "target_name": "Golisopod",
        "is_opponent": False,
    }) == "|-singleturn|p1:Golisopod|Protect"
    assert protocol_line({
        "type": "volatile",
        "target": "rillaboom",
        "target_name": "Rillaboom",
        "is_opponent": False,
        "volatile": "taunt",
        "active": True,
    }) == "|-start|p1:Rillaboom|taunt"
    assert protocol_line({
        "type": "sent_out",
        "is_opponent": False,
        "species": ["golisopod", "rillaboom"],
        "species_names": ["Golisopod", "Rillaboom"],
    }) == "|switch|p1|Golisopod & Rillaboom"
    assert protocol_line({
        "type": "mega_evolve",
        "target": "raichu",
        "target_name": "Raichu",
        "is_opponent": False,
    }) == "|-mega|p1:Raichu|"
    assert protocol_line({
        "type": "mega_evolve",
        "target": "charizard",
        "target_name": "Charizard",
        "is_opponent": True,
        "stone": "Charizardite Y",
    }) == "|-mega|p2:Charizard|Charizardite Y"
    assert protocol_line({
        "type": "switch_out",
        "target": "incineroar",
        "target_name": "Incineroar",
        "is_opponent": False,
    }) == "|switch|p1:Incineroar|out"


def test_writer_emits_standard_header_candidate_observation_and_end(tmp_path):
    archive = tmp_path / "battle.pcb.jsonl"
    transcript = tmp_path / "battle.txt"
    writer = DirectBattleLogWriter(
        archive,
        transcript,
        session_id="session-1",
        game_version="1.2.1",
        build="3796",
        created_utc="2026-09-19T12:00:00Z",
    )
    writer.consume_row({
        "sequence": 1,
        "kind": "ui_text_candidate",
        "payload": {
            "object": "0x1",
            "phase": "initial",
            "text": "Golisopod used Protect!",
        },
    })
    writer.consume_row({
        "sequence": 2,
        "kind": "ui_text_candidate",
        "payload": {
            "object": "0x2",
            "phase": "changed",
            "text": "If the user is under the effect of Grassy Terrain, this move’s priority becomes +1.",
        },
    })
    writer.consume_row({
        "sequence": 3,
        "kind": "ui_text_candidate",
        "payload": {
            "object": "0x3",
            "phase": "changed",
            "text": "The sunlight turned harsh!",
        },
    })
    writer.close()
    records = validate_archive(archive, allow_open=False)
    assert [row["kind"] for row in records] == ["header", "observation", "end"]
    assert records[0]["schema"] == "pcb.battle"
    assert records[0]["version"] == "1.0"
    assert records[0]["session_id"] == "session-1"
    assert records[0]["format"]["regulation"] == REGULATION.display
    assert records[0]["format"]["showdown_format_id"] is None
    assert records[0]["format"]["gametype"] is None
    assert records[0]["capabilities"]["state_authority"] is False
    assert records[0]["capabilities"]["command_ready"] is False
    observation = records[1]
    assert observation["assessment"] == "candidate"
    assert observation["topic"] == "subtitle"
    assert observation["data"]["text"] == "The sunlight turned harsh!"
    assert observation["data"]["interpretation"] == {"type": "weather", "weather": "sunnyday"}
    assert "protocol" not in observation
    assert records[-1]["capture_status"] == "partial"
    assert records[-1]["outcome"] == "unknown"
    assert "[Candidate] Subtitle" in transcript.read_text(encoding="utf-8")
    assert writer.emitted == 1


def test_writer_records_operator_format_without_claiming_detection(tmp_path):
    for label, expected in (("singles", REGULATION.singles_format),
                            ("doubles", REGULATION.doubles_format)):
        archive = tmp_path / f"{label}.jsonl"
        writer = DirectBattleLogWriter(archive, recorded_format=label)
        writer.close()
        header = json.loads(archive.read_text(encoding="utf-8").splitlines()[0])
        assert header["format"]["gametype"] == label
        assert header["format"]["showdown_format_id"] == expected
        assert header["format"]["format_basis"] == "operator_annotation"


def test_live_journal_writes_battle_log_sidecar(tmp_path):
    archive = tmp_path / "battle.pcb.jsonl"
    writer = DirectBattleLogWriter(archive, tmp_path / "battle.txt")
    journal = EvidenceJournal(tmp_path / "events.jsonl", battle_log=writer)
    journal.on_message({
        "type": "send",
        "payload": {
            "sequence": 1,
            "kind": "ui_text_candidate",
            "object": "0x1",
            "phase": "changed",
            "text": "Golisopod protected itself!",
        },
    }, None)
    journal.close()
    rows = validate_archive(archive, allow_open=False)
    assert rows[1]["kind"] == "observation"
    assert rows[1]["data"]["interpretation"]["type"] == "protect"
    assert rows[1]["reason"] == "subtitle_only_not_archivally_validated"


def test_export_journal_rebuilds_standard_archive_from_events(tmp_path):
    session = tmp_path / "session"
    session.mkdir()
    (session / "events.jsonl").write_text(
        json.dumps({
            "sequence": 10,
            "kind": "ui_text_candidate",
            "payload": {
                "object": "0x1",
                "phase": "changed",
                "text": "Rillaboom fell for the taunt!",
            },
        }) + "\n",
        encoding="utf-8",
    )
    (session / "manifest.json").write_text(json.dumps({
        "session_id": "saved-session",
        "package_metadata": ["versionName=1.2.1", "versionCode=3796 minSdk=23"],
        "bridge_version": "0.14.0",
        "agent_sha256": "abc123",
    }), encoding="utf-8")
    summary = export_journal(session)
    assert summary["emitted"] == 1
    compressed = session / "battle.pcb.jsonl.gz"
    assert summary["compressed_archive"] == str(compressed)
    assert not (session / "battle.pcb.jsonl").exists()
    rows = validate_archive(compressed, allow_open=False)
    assert rows[0]["session_id"] == "saved-session"
    assert rows[0]["format"]["game_version"] == "1.2.1"
    assert rows[1]["data"]["interpretation"]["volatile"] == "taunt"
    with gzip.open(compressed, "rt", encoding="utf-8") as source:
        assert source.readline().startswith('{"seq":0,"kind":"header"')


def test_writer_preserves_unparsed_subtitles_and_capture_health(tmp_path):
    archive = tmp_path / "battle.pcb.jsonl"
    writer = DirectBattleLogWriter(archive, tmp_path / "battle.txt")
    writer.consume_row({
        "sequence": 7,
        "host_monotonic_ns": 1_000_000_000,
        "kind": "ui_text_candidate",
        "payload": {"object": "0x1", "phase": "changed", "text": "A mysterious effect appeared."},
    })
    writer.consume_row({
        "sequence": 8,
        "host_monotonic_ns": 1_005_000_000,
        "kind": "sequence_gap",
        "payload": {"expected": 8, "actual": 9},
    })
    writer.consume_row({
        "sequence": 9,
        "host_monotonic_ns": 1_005_500_000,
        "kind": "detached",
        "payload": {"expected": True},
    })
    writer.consume_row({
        "sequence": 10,
        "host_monotonic_ns": 1_006_000_000,
        "kind": "finished",
        "payload": {"failed": True, "exit_code": 1},
    })
    writer.close()
    rows = validate_archive(archive, allow_open=False)
    assert rows[1]["assessment"] == "observed"
    assert rows[1]["reason"] == "unparsed_subtitle"
    assert rows[1]["t_ms"] == 0
    assert rows[2]["kind"] == "health"
    assert rows[2]["status"] == "gap"
    assert rows[2]["t_ms"] == 5
    assert rows[-1]["capture_status"] == "aborted"
    assert "source_sequence_gap" in rows[-1]["coverage"]["known_gaps"]
