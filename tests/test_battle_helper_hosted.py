import gzip
import json
from pathlib import Path

import pytest

from config.regulation import REGULATION
from src.battle_helper.hosted import HostedServices, atomic_json, validate_meta, validate_server
from src.battle_helper.log_sharing import export_session


def envelope():
    return {"schema_version": 1, "revision": "example-1", "format_id": REGULATION.doubles_format,
            "battle_data": {"schema_version": 1, "provenance": {"format": "Doubles"},
                            "species": {"pikachu": {"name": "Pikachu", "showdown_id": "pikachu"}}}}


def session(path, *, finished=True, compact=True):
    path.mkdir()
    atomic_json(path / "manifest.json", {"compact_journal": compact, "serial": "private-device", "adb": "C:/private/adb.exe"})
    atomic_json(path / "summary.json", {"failed": False, "exit_code": 0})
    rows = [
        {"kind": "attach_requested", "sequence": 1, "host_monotonic_ns": 100, "payload": {"pid": 42}},
        {"kind": "battle_world_graph_candidate", "sequence": 2, "host_monotonic_ns": 200,
         "payload": {"payload_form": "observation", "snapshot_root": "0x123456789abc", "object": "0x123456789abc", "weather_id_candidate": 2}},
        {"kind": "ui_text_candidate", "sequence": 3, "host_monotonic_ns": 250,
         "payload": {"phase": "changed", "text": "Pikachu used Thunderbolt!"}},
        {"kind": "host_error", "sequence": 4, "host_monotonic_ns": 300, "payload": {"message": "C:/private/.env"}},
    ]
    if finished:
        rows.append({"kind": "finished", "sequence": 5, "host_monotonic_ns": 400, "payload": {}})
    (path / "events.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def test_no_server_never_uses_network(tmp_path):
    def forbidden(*a, **kw):
        raise AssertionError("network must not run")
    hosted = HostedServices(home=tmp_path, server="", transport=forbidden)
    assert "not configured" in hosted.refresh_meta()
    assert not hosted.upload_allowed()
    with pytest.raises(PermissionError):
        hosted.upload_session(tmp_path)
    with pytest.raises(ValueError):
        hosted.set_upload_allowed(True)
    with pytest.raises(ValueError, match="bug-report server"):
        hosted.send_bug_report("The helper showed a blank panel")


def test_bug_report_sends_only_entered_text_after_explicit_call(tmp_path):
    calls = []
    hosted = HostedServices(home=tmp_path, server="https://helper.example",
                            transport=lambda *a, **kw: calls.append((a, kw)) or {"schema_version": 1, "receipt_id": "bug-1"})
    for message in ("short", "x" * 4001):
        with pytest.raises(ValueError, match="10 to 4000"):
            hosted.send_bug_report(message)
    assert calls == []
    assert hosted.send_bug_report("Damage tab became blank after switching.") == "bug-1"
    assert len(calls) == 1
    args, kwargs = calls[0]
    assert args[0] == "https://helper.example/v1/bug-reports"
    body = json.loads(kwargs["data"])
    assert body["message"] == "Damage tab became blank after switching."
    assert set(body) == {"schema_version", "report_id", "helper_version", "message"}
    assert kwargs["headers"]["Content-Type"] == "application/json"
    assert len(kwargs["headers"]["Idempotency-Key"]) == 64


def test_bug_report_requires_server_acknowledgment(tmp_path):
    hosted = HostedServices(home=tmp_path, server="https://helper.example",
                            transport=lambda *a, **kw: {"schema_version": 1})
    with pytest.raises(ValueError, match="acknowledge"):
        hosted.send_bug_report("The status tab did not update.")


def test_old_hosted_refresh_has_no_implicit_provider_precedence(tmp_path, monkeypatch):
    monkeypatch.setenv("BATTLE_HELPER_HOME", str(tmp_path))
    monkeypatch.setenv("BATTLE_HELPER_SERVER_URL", "https://helper.example")
    hosted = HostedServices(transport=lambda *a, **kw: envelope())
    assert "updated" in hosted.refresh_meta()
    from src.battle_helper.providers.champions_battle_data import ChampionsBattleDataProvider, load_champions_battle_data
    assert load_champions_battle_data() is None
    provider = ChampionsBattleDataProvider(hosted.cached_meta()["battle_data"])
    assert provider.species_count == 1


@pytest.mark.parametrize("failure", ["network", "format", "schema", "bad_species", "nan", "bad_provenance"])
def test_failed_refresh_preserves_previous_valid_cache(tmp_path, failure):
    def transport(*a, **kw):
        value = envelope()
        if failure == "network":
            raise TimeoutError()
        if failure == "format": value["format_id"] = "wrong"
        if failure == "schema": value["schema_version"] = 50
        if failure == "bad_species": value["battle_data"]["species"] = {"pikachu": None}
        if failure == "nan": value["invalid"] = float("nan")
        if failure == "bad_provenance": value["battle_data"]["provenance"] = []
        return value
    hosted = HostedServices(home=tmp_path, server="https://helper.example", transport=transport)
    atomic_json(hosted.cache, envelope())
    before = hosted.cache.read_bytes()
    assert "using cached" in hosted.refresh_meta()
    assert hosted.cache.read_bytes() == before


@pytest.mark.parametrize("url", ["http://helper.example", "https://user:secret@helper.example", "https://helper.example?token=x", "https://helper.example/#x", "file:///tmp/logs"])
def test_unsafe_endpoints_rejected(url):
    with pytest.raises(ValueError): validate_server(url)


def test_export_sends_only_paired_battle_text(tmp_path):
    path = session(tmp_path / "session")
    body = export_session(path)
    raw = gzip.decompress(body)
    result = json.loads(raw)
    assert b"private" not in raw and b"0x123456789abc" not in raw
    assert result["schema_version"] == 2
    assert result["redaction"] == "battle-text-redacted-v1"
    assert result["representation"] == "paired-parsed-text-v1"
    assert result["messages"] == [{"human": "Pikachu used Thunderbolt!",
                                    "machine": "|move|p1:Pikachu|thunderbolt"}]
    assert len(body) <= 8192
    assert export_session(path) == body


def test_export_removes_player_names_and_unknown_sensitive_text(tmp_path):
    path = session(tmp_path / "session")
    rows = [json.loads(line) for line in (path / "events.jsonl").read_text().splitlines()]
    rows.insert(-1, {"kind": "ui_text_candidate", "sequence": 3, "host_monotonic_ns": 250,
                     "payload": {"phase": "changed", "text": "Aaron sent out Pikachu!"}})
    rows.insert(-1, {"kind": "battle_ui_graph_candidate", "sequence": 4, "host_monotonic_ns": 260,
                     "payload": {"payload_form": "observation", "side": "player",
                                 "object": "0x123456789abc", "player_name": "Aaron",
                                 "labels": {"Name": {"text": "Mallory"}},
                                 "email": "aaron@example.com", "token": "secret-token",
                                 "notes": "C:/private/team.txt 192.168.1.10",
                                 "items": [{"hp": 78, "max_hp": 100, "name": "Aaron",
                                            "unknown_name_key": "Mallory", "status_id": 2,
                                            "experimental_counter": 7, "new_ratio": 0.25}],
                                 "panels": ["Aaron's private label"],
                                 "future_field": {"phase_code": 3, "description": "Pikachu entered"}}})
    (path / "events.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    exported = gzip.decompress(export_session(path))
    for secret in (b"Aaron", b"Mallory", b"aaron@example.com", b"secret-token",
                   b"C:/private/team.txt", b"192.168.1.10", b"unknown_name_key"):
        assert secret not in exported
    result = json.loads(exported)
    assert result["redaction"] == "battle-text-redacted-v1"
    assert any("Pikachu" in row["human"] for row in result["messages"])
    assert all(set(row) == {"human", "machine"} for row in result["messages"])
    assert b"items" not in exported and b"panels" not in exported


def test_wrapped_battle_subtitle_is_shared_as_one_redacted_message(tmp_path):
    path = session(tmp_path / "session")
    rows = [json.loads(line) for line in (path / "events.jsonl").read_text().splitlines()]
    rows.insert(-1, {"kind": "ui_text_candidate", "sequence": 6,
                     "payload": {"phase": "changed", "text": "Aaron sent out\nPikachu!"}})
    (path / "events.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    exported = json.loads(gzip.decompress(export_session(path)))
    assert exported["truncated"] is False
    assert {tuple(message.values()) for message in exported["messages"]} == {
        ("Pikachu used Thunderbolt!", "|move|p1:Pikachu|thunderbolt"),
        ("[player] sent out Pikachu!", "|switch|p2|Pikachu"),
    }


def test_manual_upload_sends_only_deidentified_body(tmp_path):
    path = session(tmp_path / "session")
    rows = [json.loads(line) for line in (path / "events.jsonl").read_text().splitlines()]
    rows.insert(-1, {"kind": "ui_text_candidate", "sequence": 3, "host_monotonic_ns": 250,
                     "payload": {"phase": "changed", "text": "Aaron sent out Pikachu!"}})
    rows.insert(-1, {"kind": "battle_ui_graph_candidate", "sequence": 4, "host_monotonic_ns": 260,
                     "payload": {"payload_form": "observation", "player_name": "Aaron"}})
    (path / "events.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    sent = []
    hosted = HostedServices(home=tmp_path, server="https://helper.example",
                            transport=lambda *a, **kw: sent.append(kw["data"]) or {"schema_version": 1, "receipt_id": "ok"})
    hosted.set_upload_allowed(True)
    assert hosted.upload_session(path) == "ok"
    delivered = gzip.decompress(sent[0])
    assert b"Aaron" not in delivered
    assert b"Pikachu" in delivered


def test_finished_archived_recording_exports_same_redacted_messages(tmp_path):
    import lzma
    path = session(tmp_path / "session")
    before = export_session(path)
    # The actual recorder archives only when compression saves space.
    raw = (path / "events.jsonl").read_bytes()
    (path / "events.jsonl.xz").write_bytes(lzma.compress(raw))
    (path / "events.jsonl").unlink()
    assert export_session(path) == before


def test_export_caps_paired_messages_and_marks_omissions(tmp_path):
    path = session(tmp_path / "session")
    rows = [json.loads(line) for line in (path / "events.jsonl").read_text().splitlines()]
    rows[-1:-1] = [
        {"kind": "ui_text_candidate", "sequence": index + 10,
         "host_monotonic_ns": 500 + index,
         "payload": {"phase": "changed", "object": f"0x{index + 1:012x}",
                     "text": "Pikachu used Thunderbolt!"}}
        for index in range(300)
    ]
    (path / "events.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    body = export_session(path)
    result = json.loads(gzip.decompress(body))
    assert len(body) <= 8 * 1024
    assert len(result["messages"]) == 256
    assert result["truncated"] is True
    assert "object" not in gzip.decompress(body).decode()


@pytest.mark.parametrize("finished,compact", [(False, True), (True, False)])
def test_active_and_raw_recordings_rejected(tmp_path, finished, compact):
    with pytest.raises(ValueError): export_session(session(tmp_path / "s", finished=finished, compact=compact))


def test_upload_needs_consent_and_explicit_call(tmp_path):
    calls = []
    hosted = HostedServices(home=tmp_path, server="https://helper.example", transport=lambda *a, **kw: calls.append((a, kw)) or {"schema_version": 1, "receipt_id": "test-1"})
    path = session(tmp_path / "session")
    with pytest.raises(PermissionError): hosted.upload_session(path)
    hosted.set_upload_allowed(True)
    assert calls == []  # opting in does not backfill old recordings
    assert hosted.upload_session(path) == "test-1"
    assert len(calls) == 1
    assert calls[0][1]["headers"]["Content-Encoding"] == "gzip"
    assert len(calls[0][1]["headers"]["Idempotency-Key"]) == 64
    hosted.set_upload_allowed(False)
    with pytest.raises(PermissionError): hosted.upload_session(path)
    assert len(calls) == 1


def test_consent_does_not_transfer_to_different_recipient(tmp_path):
    hosted = HostedServices(home=tmp_path, server="https://one.example")
    hosted.set_upload_allowed(True)
    assert not HostedServices(home=tmp_path, server="https://two.example").upload_allowed()


def test_revocation_takes_effect_even_if_preferences_cannot_be_written(tmp_path, monkeypatch):
    from src.battle_helper import hosted as module
    hosted = HostedServices(home=tmp_path, server="https://helper.example")
    hosted.set_upload_allowed(True)
    def full(*a): raise OSError("disk full")
    monkeypatch.setattr(module, "atomic_json", full)
    with pytest.raises(OSError): hosted.set_upload_allowed(False)
    assert not hosted.upload_allowed()


def test_no_redirects_for_uploads():
    from src.battle_helper.hosted import _NoRedirect
    with pytest.raises(ValueError, match="redirect"):
        _NoRedirect().redirect_request(None, None, 307, "", {}, "https://other.example")


def test_response_size_limit(monkeypatch):
    from src.battle_helper import hosted
    class Response:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def read(self, n): return b"x" * n
    class Opener:
        def open(self, *a, **kw): return Response()
    monkeypatch.setattr(hosted, "build_opener", lambda *a: Opener())
    with pytest.raises(ValueError, match="size"):
        hosted.request_json("https://helper.example", limit=10)
