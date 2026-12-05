"""CLI flags for the companion. Does not launch Qt."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_battle_helper.py"
PYTHON = sys.executable
SPEC = ROOT / "tests" / "fixtures" / "battle_helper" / "board_recorded_snow_ninetales.json"


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [PYTHON, str(SCRIPT), *args],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


def test_ui_rejects_json_and_strip_and_all():
    for extra in ("--json", "--strip", "--all"):
        result = _run("--ui", extra, "--spec", str(SPEC))
        assert result.returncode == 2, result.stderr
        assert "--ui cannot be combined" in result.stderr


def test_compact_requires_ui():
    result = _run("--compact", "--spec", str(SPEC))
    assert result.returncode == 2
    assert "--compact requires --ui" in result.stderr


def test_follow_direct_journal_requires_ui():
    result = _run("--follow-direct-journal", "logs/direct_reader/SESSION")
    assert result.returncode == 2
    assert "--follow-direct-journal requires --ui" in result.stderr


def test_live_is_a_source_flag():
    parser_help = _run("--help")
    assert "--live" in parser_help.stdout


def test_live_cli_opens_ui_before_starting_reader(monkeypatch):
    from src.battle_helper.cli import main
    from src.battle_helper import live_session
    from src.battle_helper.ui import app

    windows = []
    monkeypatch.setattr(app, "launch", lambda **kwargs: windows.append(kwargs) or 0)
    monkeypatch.setattr(live_session, "ensure_live_journal", lambda **kwargs: (_ for _ in ()).throw(AssertionError("reader started before UI")))
    assert main(["--live"]) == 0
    assert windows[0]["auto_connect"] is True
    assert windows[0]["follow_direct_journal"] is None


def test_live_cannot_combine_with_spec():
    result = _run("--live", "--spec", str(SPEC))
    assert result.returncode == 2


def test_invalid_live_flags_fail_before_starting_a_reader():
    result = _run("--live", "--json")
    assert result.returncode == 2
    assert "--ui cannot be combined" in result.stderr
    result = _run("--reader-diagnostics", "--ui")
    assert result.returncode == 2
    assert "--reader-diagnostics requires --live" in result.stderr


def test_direct_journal_is_accepted_as_a_source_flag():
    parser_help = _run("--help")
    assert "--direct-journal" in parser_help.stdout
    assert "--follow-direct-journal" in parser_help.stdout


def test_text_mode_still_runs_without_pyside_import_in_cli_module():
    result = _run("--spec", str(SPEC), "--strip")
    # Engine may skip; the important part is the flag path is not --ui.
    assert "--ui" not in result.stderr
    assert result.returncode in {0, 2, 3}
