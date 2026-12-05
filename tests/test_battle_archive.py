import json
from pathlib import Path

import pytest

from src.battle_archive import (
    BattleArchiveError,
    BattleArchiveWriter,
    compress_archive,
    validate_archive,
)


def _header():
    return {
        "summary": "Synthetic test archive.",
        "schema": "pcb.battle",
        "version": "1.0",
        "archive_id": "archive-1",
        "battle_id": "battle-1",
        "session_id": None,
        "created_utc": "2026-09-19T12:00:00Z",
        "producer": {"name": "test", "version": "1", "revision": None},
        "format": {
            "game": "synthetic",
            "game_version": None,
            "build": None,
            "gametype": "doubles",
            "regulation": None,
            "showdown_format_id": None,
            "dex_revision": None,
            "rules": None,
        },
        "perspective": {"viewpoint": "p1", "local_side": "p1"},
        "visibility": "p1",
        "sources": {"fixture": {"type": "manual", "version": "1", "epoch": "e1", "clock": "elapsed-ms"}},
        "required_features": [],
        "rendering": {"language": "en", "viewpoint": "p1", "renderer": "test-v1"},
    }


def test_documented_example_is_a_valid_open_archive():
    records = validate_archive(
        Path("docs/examples/battle_archive_v1.jsonl"),
        allow_open=True,
    )
    assert records[0]["schema"] == "pcb.battle"
    assert records[-1]["kind"] == "health"


def test_writer_validates_digest_and_deterministic_gzip(tmp_path):
    archive = tmp_path / "battle.pcb.jsonl"
    transcript = tmp_path / "battle.txt"
    writer = BattleArchiveWriter(archive, transcript, _header())
    writer.write(
        "observation",
        summary='[Candidate] Subtitle: "It could not move!"',
        t_ms=12,
        source="fixture",
        topic="subtitle",
        assessment="candidate",
        reason="subject_unresolved",
        data={"text": "It could not move!"},
    )
    writer.finalize(
        capture_status="partial",
        outcome="unknown",
        winner=None,
        coverage={"start_seen": False, "end_seen": False, "known_gaps": ["late_attach"]},
        t_ms=12,
    )
    records = validate_archive(archive, allow_open=False)
    assert records[-1]["record_count"] == 3
    assert "Partial — late attach" in transcript.read_text(encoding="utf-8")

    first = compress_archive(archive)
    first_bytes = first.read_bytes()
    first.unlink()
    second = compress_archive(archive)
    assert second.read_bytes() == first_bytes
    assert validate_archive(second, allow_open=False)[-1]["kind"] == "end"


def test_validator_rejects_digest_changes_and_undeclared_sources(tmp_path):
    archive = tmp_path / "battle.pcb.jsonl"
    writer = BattleArchiveWriter(archive, None, _header())
    writer.write(
        "health",
        t_ms=1,
        source="fixture",
        status="gap",
        reason="disconnect",
    )
    writer.finalize(
        capture_status="partial",
        coverage={"start_seen": False, "end_seen": False, "known_gaps": ["disconnect"]},
        t_ms=1,
    )
    text = archive.read_text(encoding="utf-8").replace('"reason":"disconnect"', '"reason":"overflow"')
    archive.write_text(text, encoding="utf-8", newline="\n")
    with pytest.raises(BattleArchiveError, match="content_sha256"):
        validate_archive(archive, allow_open=False)

    lines = text.splitlines()
    row = json.loads(lines[1])
    row["source"] = "missing"
    lines[1] = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
    archive.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    with pytest.raises(BattleArchiveError, match="undeclared source"):
        validate_archive(archive, allow_open=False)


def test_checked_in_json_schema_is_valid_json():
    schema = json.loads(
        Path("docs/schemas/battle_archive_v1.schema.json").read_text(encoding="utf-8")
    )
    assert schema["$schema"].endswith("2020-12/schema")
    assert schema["title"] == "PCB Battle Log 1.0 record"


def test_writer_rejects_unsafe_json_integers(tmp_path):
    writer = BattleArchiveWriter(tmp_path / "battle.pcb.jsonl", None, _header())
    with pytest.raises(BattleArchiveError, match="exact JSON range"):
        writer.write(
            "observation",
            t_ms=1,
            source="fixture",
            topic="native_id",
            assessment="observed",
            data={"native_id": 2**53},
        )
    writer.close()
