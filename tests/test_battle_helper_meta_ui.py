"""Desktop metadata controls report the direct source and persist offline use."""

import json
import pytest

from PySide6.QtWidgets import QMessageBox

from src.battle_helper.runtime import LEAN_PROFILE
from src.battle_helper.ui.controller import HelperController
from src.battle_helper.ui.desktop_services import DesktopServices
from src.battle_helper.ui.main_window import CompanionWindow


def test_offline_setting_persists_without_starting_network(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("BATTLE_HELPER_HOME", str(tmp_path))
    controller = HelperController(start_worker=False)
    window = CompanionWindow(controller)
    services = DesktopServices(window, LEAN_PROFILE)
    window.desktop_services = services
    services.bug_report_tab.message.setPlainText("The damage tab went blank after switching.")
    assert not services.bug_report_tab.send.isEnabled()
    assert not services.offline_action.isChecked()
    services.offline_action.trigger()
    assert controller.metadata_offline
    assert json.loads((tmp_path / "desktop.json").read_text())["metadata_offline"] is True
    window.close()
    reopened = HelperController(start_worker=False)
    assert reopened.metadata_offline
    reopened.close()


def test_status_separates_upstream_and_upload_destination(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("BATTLE_HELPER_HOME", str(tmp_path))
    monkeypatch.setenv("BATTLE_HELPER_SERVER_URL", "https://uploads.example")
    shown = []
    monkeypatch.setattr(QMessageBox, "exec", lambda box: shown.append(box.text()))
    controller = HelperController(start_worker=False, metadata_offline=True)
    window = CompanionWindow(controller)
    services = DesktopServices(window, LEAN_PROFILE)
    window.desktop_services = services
    services._meta_last_event = "<script>alert(1)</script>"
    services.status()
    text = shown[0]
    assert "championsbattledata.com" in text
    assert "Singles:" in text and "Doubles:" in text
    assert "https://uploads.example" in text
    assert "&lt;script&gt;" in text and "<script>" not in text
    assert "Network refresh: offline" in text
    window.close()


def test_auto_share_opt_in_has_no_manual_upload_action(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("BATTLE_HELPER_HOME", str(tmp_path))
    monkeypatch.setenv("BATTLE_HELPER_SERVER_URL", "https://uploads.example")
    prompts = []
    monkeypatch.setattr(QMessageBox, "question", lambda *args: prompts.append(args[1:3]) or QMessageBox.Yes)
    controller = HelperController(start_worker=False)
    window = CompanionWindow(controller)
    services = DesktopServices(window, LEAN_PROFILE)
    window.desktop_services = services
    services._job = lambda *args: None
    assert services.sharing.text() == "Automatically share parsed battle logs"
    assert not hasattr(services, "upload")
    services.sharing.trigger()
    assert services.hosted.upload_allowed()
    assert services.hosted.auto_enabled_at() is not None
    assert len(prompts) == 1 and prompts[0][0] == "Battle data sharing"
    assert "Agree to share your battle data to help improve helper?" in prompts[0][1]
    assert "readable and machine-readable" in prompts[0][1]
    assert "Redaction may miss names" in prompts[0][1]
    assert "https://uploads.example" in prompts[0][1]
    window.close()


def test_bug_report_tab_sends_only_on_click(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("BATTLE_HELPER_HOME", str(tmp_path))
    monkeypatch.setenv("BATTLE_HELPER_SERVER_URL", "https://uploads.example")
    controller = HelperController(start_worker=False)
    window = CompanionWindow(controller)
    services = DesktopServices(window, LEAN_PROFILE)
    window.desktop_services = services
    tabs = window._tabs_widget
    assert tabs.tabText(tabs.count() - 1) == "Bug Report"
    jobs = []
    services._job = lambda name, fn: jobs.append((name, fn))
    sent = []
    services.hosted.transport = lambda *a, **kw: sent.append(kw) or {"schema_version": 1, "receipt_id": "bug-1"}
    tab = services.bug_report_tab
    assert not tab.send.isEnabled() and sent == []
    tab.message.setPlainText("The damage tab went blank after switching.")
    assert tab.send.isEnabled() and sent == []
    tab.send.click()
    assert len(jobs) == 1 and jobs[0][0] == "Reporting bug"
    assert tab.busy and not tab.send.isEnabled()
    services._complete("Reporting bug", jobs[0][1](), "")
    assert len(sent) == 1 and tab.message.toPlainText() == ""
    assert "sent" in tab.status.text().lower()
    window.close()


@pytest.mark.parametrize("source_kind", ["none", "live"])
def test_single_paste_menu_saves_shared_team_without_asking_for_format(qapp, tmp_path, monkeypatch, source_kind):
    from PySide6.QtWidgets import QDialog, QTextEdit
    from config.helper_paths import own_team_file
    from config.regulation import REGULATION
    from src.battle_helper.own_teams import imported_team_file
    from test_battle_helper_team_import import PASTE

    monkeypatch.setenv("BATTLE_HELPER_STANDALONE", "1")
    monkeypatch.setenv("BATTLE_HELPER_HOME", str(tmp_path))
    monkeypatch.setenv("BATTLE_HELPER_SERVER_URL", "")
    def paste(dialog):
        assert dialog.windowTitle() == "Paste my Champions team"
        dialog.findChild(QTextEdit).setPlainText(PASTE)
        return QDialog.Accepted
    monkeypatch.setattr(QDialog, "exec", paste)
    monkeypatch.setattr(QMessageBox, "information", lambda *args: QMessageBox.Ok)
    window = CompanionWindow(HelperController(start_worker=False))
    window.controller.source_kind = source_kind
    services = DesktopServices(window, LEAN_PROFILE)
    window.desktop_services = services
    actions = window.menuBar().actions()
    helper_action = next(action for action in actions if action.text() == "&Helper")
    menu = helper_action.menu()
    imports = [action for action in menu.actions() if action.text().startswith("Paste my")]
    assert len(imports) == 1 and imports[0].text() == "Paste my team…"
    imports[0].trigger()
    assert window.controller.source_kind == source_kind
    assert imported_team_file().is_file() and services._has_saved_team()
    assert not own_team_file(REGULATION.singles_format).exists()
    assert not own_team_file(REGULATION.doubles_format).exists()
    window.close()


def test_live_metadata_prioritizes_shared_import_and_selected_format_team(qapp, tmp_path, monkeypatch):
    from config.regulation import REGULATION
    from src.battle_helper.contracts import BattleSnapshot
    from src.battle_helper.team_import import save_champions_team_paste
    from test_battle_helper_team_import import PASTE
    from test_battle_helper_own_teams import CURRENT

    monkeypatch.setenv("BATTLE_HELPER_STANDALONE", "1")
    monkeypatch.setenv("BATTLE_HELPER_HOME", str(tmp_path))
    save_champions_team_paste(PASTE)
    save_champions_team_paste(CURRENT, REGULATION.singles_format)
    controller = HelperController(start_worker=False, metadata_offline=True)
    queued = []
    monkeypatch.setattr(controller._meta_refresh, "activate_format",
                        lambda fmt, *, imported: queued.append((fmt, imported)))
    for fmt in (REGULATION.singles_format, REGULATION.doubles_format):
        controller._schedule_live_metadata(BattleSnapshot(format_id=fmt))
    assert queued == [(REGULATION.singles_format, ("Hippowdon", "Indeedee", "Metagross")),
                      (REGULATION.doubles_format, ("Hippowdon", "Indeedee"))]
    controller.close()


def test_direct_journal_picker_starts_in_recordings_folder(qapp, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog
    monkeypatch.setenv("BATTLE_HELPER_STANDALONE", "1")
    monkeypatch.setenv("BATTLE_HELPER_HOME", str(tmp_path))
    opened = []
    def choose(*args):
        opened.append(args)
        return "", ""
    monkeypatch.setattr(QFileDialog, "getOpenFileName", choose)
    window = CompanionWindow(HelperController(start_worker=False, metadata_offline=True))
    window._open_direct_journal()
    assert opened[0][2] == str(tmp_path / "logs" / "direct_reader")
    assert "*.jsonl.xz" in opened[0][3]
    window.close()
