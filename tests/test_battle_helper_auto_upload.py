"""Automatic sharing remains opt-in, bounded, and receipt backed."""
import json
import lzma
import os

from src.battle_helper.auto_upload import AutoUploader
from src.battle_helper.hosted import HostedServices, atomic_json


def session(path, *, complete=True, compact=True, stamp=1100):
    path.mkdir()
    atomic_json(path / "manifest.json", {"compact_journal": compact})
    if complete:
        atomic_json(path / "summary.json", {"exit_code": 0, "failed": False})
    rows = [{"kind": "battle_world_graph_candidate", "sequence": 1,
             "host_monotonic_ns": 100, "payload": {"payload_form": "observation", "hp": 100}},
            {"kind": "ui_text_candidate", "sequence": 2,
             "host_monotonic_ns": 150,
             "payload": {"phase": "changed", "text": "Pikachu used Thunderbolt!"}}]
    if complete:
        rows.append({"kind": "finished", "sequence": 3, "host_monotonic_ns": 200, "payload": {}})
    (path / "events.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    if complete:
        os.utime(path / "summary.json", (stamp, stamp))
    return path


def test_opt_in_uploads_only_new_completed_recordings_once(tmp_path, monkeypatch):
    monkeypatch.setattr("src.battle_helper.hosted.time.time", lambda: 1000)
    logs = tmp_path / "logs"
    logs.mkdir()
    session(logs / "old", stamp=900)
    session(logs / "new", stamp=1100)
    session(logs / "active", complete=False)
    session(logs / "raw", compact=False)
    sent = []
    hosted = HostedServices(home=tmp_path, server="https://uploads.example",
                            transport=lambda *a, **kw: sent.append(kw) or {"schema_version": 1, "receipt_id": "ack-1"})
    queue = AutoUploader(hosted, logs, now=lambda: 1200)
    assert queue.scan_once().uploaded == 0 and sent == []
    hosted.set_upload_allowed(True)
    result = queue.scan_once()
    assert (result.uploaded, result.failed) == (1, 0)
    assert len(sent) == 1
    assert queue.scan_once().uploaded == 0 and len(sent) == 1
    assert AutoUploader(HostedServices(home=tmp_path, server="https://uploads.example",
                                       transport=lambda *a, **kw: sent.append(kw) or {"schema_version": 1, "receipt_id": "ack-1"}),
                        logs, now=lambda: 1200).scan_once().uploaded == 0
    hosted.set_upload_allowed(False)
    assert queue.scan_once().uploaded == 0


def test_archived_finished_recording_is_still_upload_eligible(tmp_path, monkeypatch):
    monkeypatch.setattr("src.battle_helper.hosted.time.time", lambda: 1000)
    logs = tmp_path / "logs"
    logs.mkdir()
    folder = session(logs / "archived", stamp=1100)
    raw = folder / "events.jsonl"
    (folder / "events.jsonl.xz").write_bytes(lzma.compress(raw.read_bytes()))
    raw.unlink()
    sent = []
    hosted = HostedServices(home=tmp_path, server="https://uploads.example",
                            transport=lambda *a, **kw: sent.append(kw) or {"schema_version": 1, "receipt_id": "ack-archive"})
    hosted.set_upload_allowed(True)
    assert AutoUploader(hosted, logs, now=lambda: 1200).scan_once().uploaded == 1
    assert len(sent) == 1


def test_failed_upload_waits_for_retry_and_recovers(tmp_path, monkeypatch):
    monkeypatch.setattr("src.battle_helper.hosted.time.time", lambda: 1000)
    logs = tmp_path / "logs"
    logs.mkdir()
    session(logs / "new", stamp=1100)
    now = [1200]
    calls = []
    def transport(*a, **kw):
        calls.append(kw)
        if len(calls) == 1:
            raise TimeoutError("temporarily unavailable")
        return {"schema_version": 1, "receipt_id": "ack-2"}
    hosted = HostedServices(home=tmp_path, server="https://uploads.example", transport=transport)
    hosted.set_upload_allowed(True)
    queue = AutoUploader(hosted, logs, now=lambda: now[0])
    assert queue.scan_once().failed == 1
    assert queue.scan_once().uploaded == 0 and len(calls) == 1
    now[0] += 301
    assert queue.scan_once().uploaded == 1 and len(calls) == 2
    assert calls[0]["headers"]["Idempotency-Key"] == calls[1]["headers"]["Idempotency-Key"]


def test_old_manual_consent_does_not_enable_automatic_uploads(tmp_path):
    atomic_json(tmp_path / "sharing.json", {"schema_version": 1, "allow_upload": True,
                                            "server": "https://uploads.example"})
    hosted = HostedServices(home=tmp_path, server="https://uploads.example")
    assert not hosted.upload_allowed()
    assert hosted.auto_enabled_at() is None


def test_boolean_consent_timestamp_cannot_backfill_old_recordings(tmp_path):
    atomic_json(tmp_path / "sharing.json", {"schema_version": 1, "allow_upload": True,
                                            "server": "https://uploads.example",
                                            "mode": "automatic", "enabled_at": True})
    hosted = HostedServices(home=tmp_path, server="https://uploads.example")
    assert not hosted.upload_allowed()
    assert hosted.auto_enabled_at() is None


def test_recording_without_parsed_battle_text_is_skipped_without_network(tmp_path, monkeypatch):
    monkeypatch.setattr("src.battle_helper.hosted.time.time", lambda: 1000)
    logs = tmp_path / "logs"
    logs.mkdir()
    folder = session(logs / "no_text", stamp=1100)
    rows = [json.loads(line) for line in (folder / "events.jsonl").read_text().splitlines()]
    rows = [row for row in rows if row["kind"] != "ui_text_candidate"]
    (folder / "events.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    sent = []
    hosted = HostedServices(home=tmp_path, server="https://uploads.example",
                            transport=lambda *a, **kw: sent.append(kw))
    hosted.set_upload_allowed(True)
    queue = AutoUploader(hosted, logs, now=lambda: 1200)
    assert queue.scan_once().skipped == 1
    assert queue.scan_once().skipped == 0
    assert sent == []


def test_recording_disappearing_during_scan_does_not_interrupt_queue(tmp_path, monkeypatch):
    monkeypatch.setattr("src.battle_helper.hosted.time.time", lambda: 1000)
    logs = tmp_path / "logs"
    logs.mkdir()
    session(logs / "new", stamp=1100)
    sent = []
    hosted = HostedServices(home=tmp_path, server="https://uploads.example",
                            transport=lambda *a, **kw: sent.append(kw))
    hosted.set_upload_allowed(True)

    def vanished(_folder):
        raise FileNotFoundError("The recorder closed or moved the journal")

    monkeypatch.setattr("src.battle_helper.auto_upload.recorded_events_path", vanished)
    assert AutoUploader(hosted, logs, now=lambda: 1200).scan_once().uploaded == 0
    assert sent == []
