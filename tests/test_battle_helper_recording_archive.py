import json
import lzma

from src.battle_helper.recording_archive import archive_finished_journal, recorded_events_path
from src.battle_helper.live_session import session_follow_state


def test_finished_journal_archives_losslessly_and_remains_classifiable(tmp_path):
    rows = ([{"kind": "metadata", "sequence": i, "payload": {"name": "repeat"}}
             for i in range(5000)] +
            [{"kind": "finished", "payload": {"failed": False}}])
    raw = "".join(json.dumps(row) + "\n" for row in rows).encode()
    (tmp_path / "events.jsonl").write_bytes(raw)
    (tmp_path / "summary.json").write_text(json.dumps({"exit_code": 0, "failed": False}))

    archived = archive_finished_journal(tmp_path)

    assert archived == tmp_path / "events.jsonl.xz"
    assert not (tmp_path / "events.jsonl").exists()
    assert lzma.open(archived, "rb").read() == raw
    assert recorded_events_path(tmp_path) == archived
    assert session_follow_state(tmp_path) == "stopped"


def test_archive_keeps_raw_when_compression_would_grow_it(tmp_path):
    raw = tmp_path / "events.jsonl"
    raw.write_bytes(b"abc")
    assert archive_finished_journal(tmp_path) == raw
    assert raw.read_bytes() == b"abc"
