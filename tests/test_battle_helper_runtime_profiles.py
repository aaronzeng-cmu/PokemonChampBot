"""Independent launch profiles must use the same implementation and results."""

import json
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

from src.battle_helper.runtime import LEAN_PROFILE, STANDARD_PROFILE

ROOT = Path(__file__).resolve().parents[1]


def entrypoint(monkeypatch, name):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return runpy.run_path(str(ROOT / "scripts" / name))


def test_launchers_share_one_cli(monkeypatch):
    from src.battle_helper.cli import main

    standard = entrypoint(monkeypatch, "run_battle_helper.py")
    lean = entrypoint(monkeypatch, "run_battle_helper_lean.py")
    assert standard["main"] is main
    assert lean["shared_main"] is main


@pytest.mark.parametrize("script,profile", [
    ("run_battle_helper.py", STANDARD_PROFILE),
    ("run_battle_helper_lean.py", LEAN_PROFILE),
])
def test_profile_reaches_deferred_reader_and_shared_ui(monkeypatch, script, profile):
    from src.battle_helper import live_session
    from src.battle_helper.ui import app

    readers, windows = [], []
    monkeypatch.setattr(live_session, "ensure_live_journal", lambda **kw: readers.append(kw))
    monkeypatch.setattr(app, "launch", lambda **kw: windows.append(kw) or 0)
    assert entrypoint(monkeypatch, script)["main"](["--live"]) == 0
    assert readers == []
    assert windows[0]["runtime_profile"] is profile
    assert windows[0]["auto_connect"] is True
    assert windows[0]["follow_direct_journal"] is None


def test_lean_cannot_accidentally_start_diagnostic_reader(monkeypatch, capsys):
    from src.battle_helper import live_session

    def unexpected(**kw):
        raise AssertionError("must reject before starting a reader")

    monkeypatch.setattr(live_session, "ensure_live_journal", unexpected)
    assert entrypoint(monkeypatch, "run_battle_helper_lean.py")["main"](["--live", "--reader-diagnostics"]) == 2
    assert "diagnostics disabled" in capsys.readouterr().err


@pytest.mark.parametrize("existing_lean,want_diagnostics", [(False, False), (True, True)])
def test_incompatible_running_reader_is_not_reused_or_replaced(tmp_path, monkeypatch, existing_lean, want_diagnostics):
    from src.battle_helper import live_session

    session = tmp_path / "running"
    session.mkdir()
    (session / "manifest.json").write_text(json.dumps({"helper_only": existing_lean}))
    monkeypatch.setattr(live_session, "find_live_session", lambda *a, **kw: session)

    def unexpected(**kw):
        raise AssertionError("must not start a second reader")

    with pytest.raises(RuntimeError, match="different profile"):
        live_session.ensure_live_journal(
            diagnostics=want_diagnostics, require_matching_profile=True, start=unexpected,
        )
    assert not (session / "stop.request").exists()


@pytest.mark.parametrize("existing_lean", [False, True])
def test_matching_running_reader_is_shared(tmp_path, monkeypatch, existing_lean):
    from src.battle_helper import live_session

    (tmp_path / "manifest.json").write_text(json.dumps({"helper_only": existing_lean}))
    monkeypatch.setattr(live_session, "find_live_session", lambda *a, **kw: tmp_path)
    assert live_session.ensure_live_journal(
        diagnostics=not existing_lean, require_matching_profile=True,
    ) == tmp_path


def test_geometry_preferences_are_separate(qapp):
    from src.battle_helper.ui.window_anchor import settings

    previous = qapp.property("battleHelperSettingsApp")
    try:
        qapp.setProperty("battleHelperSettingsApp", STANDARD_PROFILE.settings_application)
        assert settings().applicationName() == "BattleHelper"
        qapp.setProperty("battleHelperSettingsApp", LEAN_PROFILE.settings_application)
        assert settings().applicationName() == "BattleHelperLean"
    finally:
        qapp.setProperty("battleHelperSettingsApp", previous)


def test_lean_analysis_works_with_ocr_and_training_imports_blocked():
    # Simulate an installation without heavyweight optional packages. Both
    # entry points must still produce the same speed advice on a real board.
    program = r'''
import importlib.abc, runpy, sys
from pathlib import Path
class NoOptionalRuntime(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch','cv2','easyocr','ultralytics','pytesseract'} or fullname in {'src.cv_bridge.action_executor','src.cv_bridge.perception'}:
            raise ImportError('optional runtime forbidden: ' + fullname)
sys.meta_path.insert(0, NoOptionalRuntime())
script = sys.argv[1]
sys.path.insert(0, str(Path('scripts').resolve()))
sys.argv = [script, '--spec', 'tests/fixtures/battle_helper/board_recorded_snow_ninetales.json', '--strip']
runpy.run_path(script, run_name='__main__')
'''
    results = [subprocess.run(
        [sys.executable, "-c", program, f"scripts/{name}"], cwd=ROOT,
        capture_output=True, text=True, timeout=60,
    ) for name in ("run_battle_helper.py", "run_battle_helper_lean.py")]
    for result in results:
        assert result.returncode == 0, result.stderr
    assert results[0].stdout == results[1].stdout
    assert results[0].stdout.strip()
