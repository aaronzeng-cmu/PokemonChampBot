"""QApplication entry for the battle helper companion."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from config.helper_paths import own_team_file, standalone, user_root
from config.regulation import REGULATION
from .theme import apply_theme
from ..runtime import HelperRuntimeProfile, STANDARD_PROFILE
from ..own_teams import imported_team_file


def require_pyside6() -> None:
    try:
        import PySide6  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "PySide6 is required for --ui. Install with:\n"
            "  pip install -r requirements-ui.txt"
        ) from exc


def _instance_lock(path: Path):
    """Return a process-held UI lock, or None when a helper is already open."""

    from PySide6.QtCore import QLockFile

    path.parent.mkdir(parents=True, exist_ok=True)
    lock = QLockFile(str(path))
    lock.setStaleLockTime(30_000)
    return lock if lock.tryLock(0) else None


def portable_startup_state(*, explicit_source: bool = False) -> tuple[bool, bool]:
    """First-use setup prompt, then automatic live follow for saved teams."""

    if not standalone() or explicit_source:
        return False, False
    from ..hosted import read_json
    try:
        prefs = read_json(user_root() / "desktop.json", 16384)
    except (OSError, ValueError):
        prefs = {}
    if not isinstance(prefs, dict):
        prefs = {}
    has_team = (imported_team_file().is_file() or
                any(own_team_file(format_id).is_file() for format_id in
                    (REGULATION.singles_format, REGULATION.doubles_format)))
    show_setup = prefs.get("setup_prompt_seen") is not True
    return show_setup, has_team and not show_setup


def launch(
    *,
    spec: Path | None = None,
    replay: Path | None = None,
    direct_journal: Path | None = None,
    follow_direct_journal: Path | None = None,
    owned_reader_session: Path | None = None,
    auto_connect: bool = False,
    compact: bool = False,
    helper_config=None,
    showdown: Path | None = None,
    runtime_profile: HelperRuntimeProfile = STANDARD_PROFILE,
    format_id: str | None = None,
    battle_data_path: Path | None = None,
    metadata_offline: bool = False,
    language: str | None = None,
    argv: list[str] | None = None,
) -> int:
    require_pyside6()
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from .controller import HelperController
    from .main_window import CompanionWindow

    lock = _instance_lock(user_root() / "battle_helper_ui.lock")
    if lock is None:
        print("Battle helper is already open; using the existing window.", file=sys.stderr)
        return 0
    try:
        os.environ.setdefault("QT_ENABLE_HIGHDPI_SCALING", "1")
        app = QApplication.instance() or QApplication(argv or sys.argv)
        app.setProperty("battleHelperSettingsApp", runtime_profile.settings_application)
        from ..localization import saved_language
        from .localization import install_localization
        language = language or saved_language()
        install_localization(app, language)
        apply_theme(app)
        controller = HelperController(helper_config=helper_config, showdown=showdown, format_id=format_id,
                                      battle_data_path=battle_data_path, metadata_offline=metadata_offline,
                                      language=language)
        window = CompanionWindow(controller)
        from .desktop_services import DesktopServices
        show_setup, reconnect = portable_startup_state(explicit_source=any(
            path is not None for path in (spec, replay, direct_journal, follow_direct_journal)
        ))
        window.desktop_services = DesktopServices(
            window, runtime_profile, owned_session=owned_reader_session,
            auto_connect=auto_connect or reconnect,
        )
        window.setWindowTitle(runtime_profile.label)
        window.show()
        if show_setup:
            QTimer.singleShot(0, window.desktop_services.show_setup)
        from ..telemetry import mark
        mark("ui_shown", profile=runtime_profile.name)
        if spec is not None:
            window.controller.open_spec(spec)
        elif replay is not None:
            window.controller.open_replay(replay)
        elif follow_direct_journal is not None:
            window.controller.open_direct_follow(follow_direct_journal)
        elif direct_journal is not None:
            window.controller.open_direct_journal(direct_journal)
        if compact:
            window._show_overlay()
        return app.exec()
    finally:
        lock.unlock()
