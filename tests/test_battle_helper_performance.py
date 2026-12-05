"""Keep passive startup free of training/OCR and verify lean recording parity."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("module", [
    "src.battle_helper.direct_ingress",
    "src.battle_helper.live_session",
    "src.cv_bridge.direct_reader",
])
def test_passive_imports_do_not_load_optional_runtimes(module):
    code = (
        f"import {module}; import sys; "
        "assert not any(name in sys.modules for name in "
        "('torch', 'cv2', 'src.cv_bridge.action_executor', 'src.cv_bridge.perception'))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr


def test_package_exports_still_resolve_without_executor():
    from src.cv_bridge import BattleFormat, LiveBattleTracker
    from src.cv_bridge.battle_format import BattleFormat as SharedFormat
    from src.cv_bridge.state_tracker import LiveBattleTracker as Tracker

    assert BattleFormat is SharedFormat
    assert LiveBattleTracker is Tracker


def test_disabled_optional_sources_are_not_loaded(monkeypatch):
    from src.battle_helper import service
    from src.battle_helper.dex import get_dex

    def unexpected(*args, **kwargs):
        raise AssertionError("disabled data source was loaded")

    for name in ("load_pikalytics", "load_champions_battle_data", "build_team_index", "match_teams"):
        monkeypatch.setattr(service, name, unexpected)
    instance = service.BattleHelperService(
        engine=object(), dex=get_dex(),
        config=service.HelperConfig(include_meta_fallback=False, include_public_teams=False),
    )
    assert instance.team_index.version == "disabled"
    assert instance.hypotheses_for(None) == ()


def test_ui_receives_optional_data_flags(monkeypatch, tmp_path):
    import runpy
    from src.battle_helper.ui import app

    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    main = runpy.run_path(str(ROOT / "scripts" / "run_battle_helper.py"))["main"]
    calls = []
    monkeypatch.setattr(app, "launch", lambda **kwargs: calls.append(kwargs) or 0)
    assert main(["--ui", "--no-teams", "--no-meta", "--showdown", str(tmp_path)]) == 0
    assert calls[0]["helper_config"].include_public_teams is False
    assert calls[0]["helper_config"].include_meta_fallback is False
    assert calls[0]["showdown"] == tmp_path


def test_helper_state_reads_preserve_state_without_encoding_policy(monkeypatch):
    from src.cv_bridge.direct_policy_source import DirectPolicySource
    from test_direct_policy_source import _packet

    source = DirectPolicySource(clock_mode="replay")
    packet = _packet(sequence=1, source_time_ns=100)
    result = source.consume_row({
        "sequence": 1, "host_monotonic_ns": 100,
        "kind": "battle_ui_graph_candidate", "payload": packet["ui"],
    })
    full = source._shadow.comparison_snapshot()
    assert full["policy"]["observation_shape"] == [39, 25]
    full["policy"] = None

    def unexpected(**kwargs):
        raise AssertionError("passive helper encoded bot tensors")

    monkeypatch.setattr(source.shadow_tracker, "get_model_inputs", unexpected)
    assert source._shadow.comparison_snapshot(include_policy=False) == full
    assert "vanilluxe" in source._player_species_ids()
    helper = source.helper_packet(result)
    assert helper is not None
    assert helper["actives"]["us"]["A"]["species"].lower() == "vanilluxe"
    assert helper["taps_enabled"] is False


def test_lean_reader_preserves_journal_and_disables_only_sidecars(tmp_path, monkeypatch):
    from src.cv_bridge import direct_reader as reader

    metadata = tmp_path / "tmp" / "direct_reader" / "global-metadata.dat"
    metadata.parent.mkdir(parents=True)
    metadata.write_bytes(b"offline test metadata")
    monkeypatch.setattr(reader, "ROOT", tmp_path)
    monkeypatch.setattr(reader, "validate_build_metadata", lambda *args: "test")
    monkeypatch.setattr(reader, "build_source", lambda *args, **kwargs: "// offline")
    monkeypatch.setattr(reader, "bounded_call", lambda frida, timeout, call: call())
    monkeypatch.setattr(reader, "adb_read", lambda *args: (
        "versionName=1.2.1\nversionCode=3796" if "dumpsys" in args else "123"
    ))
    active_output = None

    class Script:
        def on(self, event, callback):
            self.callback = callback

        def load(self):
            self.callback({"type": "send", "payload": {"sequence": 1, "kind": "ready"}}, None)
            self.callback({"type": "send", "payload": {
                "sequence": 2, "kind": "ui_text_candidate", "text": "Protect",
            }}, None)
            (active_output / "stop.request").touch()

        def unload(self):
            pass

    session = SimpleNamespace(on=lambda *args: None, create_script=lambda *args, **kwargs: Script(), detach=lambda: None)
    frida = SimpleNamespace(__version__=reader.FRIDA_VERSION, get_device=lambda *args, **kwargs: SimpleNamespace(attach=lambda *args, **kwargs: session))
    original_import = reader.importlib.import_module
    monkeypatch.setattr(reader.importlib, "import_module", lambda name, *args, **kwargs: (
        frida if name == "frida" else original_import(name, *args, **kwargs)
    ))
    journals = []
    for helper_only in (False, True):
        active_output = tmp_path / ("lean" if helper_only else "diagnostics")
        args = SimpleNamespace(
            mode="memory-battle", helper_only=helper_only, record_screens=False, raw_journal=False,
            seconds=1, screen_interval=1, max_recording_mb=64, max_events=100,
            adb="offline", serial="offline", realm="native", bridge=None, output=active_output,
        )
        assert reader.run(args) == 0
        manifest = json.loads((active_output / "manifest.json").read_text())
        assert manifest["a6_canary"] is (not helper_only)
        assert manifest["native_ids"] is (not helper_only)
        assert manifest["battle_log"] is (not helper_only)
        assert manifest["control_enabled"] is False
        assert manifest["taps_enabled"] is False
        for filename in ("a6_canary.jsonl", "native_ids.jsonl", "battle.pcb.jsonl.gz", "battle.txt"):
            assert (active_output / filename).exists() is (not helper_only)
        from src.battle_helper.recording_archive import open_recorded_events
        with open_recorded_events(active_output) as stream:
            rows = [json.loads(line) for line in stream]
        journals.append([(row["sequence"], row["kind"], row["payload"]) for row in rows])
    assert journals[0] == journals[1]


@pytest.mark.parametrize("mode,screens,raw", [("modules", False, False), ("memory-battle", True, False), ("memory-battle", False, True)])
def test_lean_reader_rejects_conflicting_modes_before_attach(mode, screens, raw):
    from src.cv_bridge.direct_reader import run

    with pytest.raises(ValueError, match="helper-only"):
        run(SimpleNamespace(helper_only=True, mode=mode, record_screens=screens, raw_journal=raw))
