"""Desktop setup and user-controlled hosted services, shared by both profiles."""
from __future__ import annotations

from pathlib import Path
from datetime import datetime, timezone
from html import escape
import os
import threading

from PySide6.QtCore import QObject, QTimer, Signal, Qt
from PySide6.QtGui import QActionGroup
from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QLabel,
                               QLineEdit, QMessageBox, QPushButton, QTextEdit, QVBoxLayout)

from config.helper_paths import own_team_file, user_root, standalone, working_root
from config.regulation import REGULATION
from ..hosted import HostedServices, atomic_json, read_json
from ..auto_upload import AutoUploader
from ..own_teams import imported_team_file
from .bug_report import BugReportTab
from ..meta_cache import MetaCache
from ..providers.champions_battle_data import normalize_species_id
from ..telemetry import mark
from ..adb_discovery import find_ldplayer_adb
from .localization import tr


class DesktopServices(QObject):
    completed = Signal(str, object, str)

    def __init__(self, window, profile, *, owned_session: Path | None = None,
                 auto_connect: bool = False):
        super().__init__(window)
        self.window, self.profile = window, profile
        self.closed = False
        self._connection_cancelled = False
        self._ownership_lock = threading.Lock()
        self.owned_session = owned_session
        self._reader_timer = QTimer(self)
        self._reader_timer.setInterval(2500)
        self._reader_timer.timeout.connect(self._check_owned_reader)
        if owned_session is not None:
            self._reader_timer.start()
        self._auto_connect = bool(auto_connect)
        self._auto_timer = QTimer(self)
        self._auto_timer.setInterval(5_000)
        self._auto_timer.timeout.connect(self._retry_auto_connect)
        self.busy = set()
        self.completed.connect(self._complete)
        self.connection_notice = QLabel("LDPlayer: ready", window)
        self.connection_notice.setToolTip("Use Helper → Connect to LDPlayer to start the reader")
        window.statusBar().addPermanentWidget(self.connection_notice)
        try:
            self.hosted = HostedServices()
        except (ValueError, OSError):
            self.hosted = HostedServices(server="")
        self.auto_uploader = AutoUploader(self.hosted, working_root() / "logs" / "direct_reader")
        self.bug_report_tab = BugReportTab(server_configured=bool(self.hosted.server))
        self.bug_report_tab.submitRequested.connect(self._send_bug_report)
        window.add_bug_report_tab(self.bug_report_tab)
        self._upload_timer = QTimer(self)
        self._upload_timer.setInterval(60_000)
        self._upload_timer.timeout.connect(self._auto_upload)
        self._upload_timer.start()
        menu = window.menuBar().addMenu("&Helper")
        menu.addAction("Setup…", self.show_setup)
        from ..localization import LANGUAGES
        self.language_menu = menu.addMenu("Language / 语言")
        self.language_menu.setToolTip("Change the helper UI and game detection language together")
        self.language_group = QActionGroup(self)
        self.language_group.setExclusive(True)
        for code, label in LANGUAGES.items():
            action = self.language_menu.addAction(label)
            action.setData(code)
            action.setCheckable(True)
            action.setChecked(code == window.controller.language)
            self.language_group.addAction(action)
        self.language_group.triggered.connect(lambda action: self.change_language(action.data()))
        self.connect_action = menu.addAction("Connect to LDPlayer", self.connect_live)
        self.connect_action.setToolTip("Available when the helper is not already following a reader")
        self.connect_action.setEnabled(window.controller.source_kind != "live")
        window.controller.presentationChanged.connect(
            lambda _presentation: self.connect_action.setEnabled(window.controller.source_kind != "live")
        )
        menu.addAction("Disconnect owned reader", self.disconnect)
        menu.addAction("Emulator settings…", self.settings)
        menu.addAction("Paste my team…", self.import_team)
        menu.addAction("Saved teams…", self.show_saved_teams)
        menu.addAction("Clean up old finished recordings…", self.cleanup_logs)
        menu.addSeparator()
        self.sharing = menu.addAction("Automatically share parsed battle logs")
        self.sharing.setCheckable(True)
        self.sharing.setChecked(self.hosted.upload_allowed())
        self.sharing.toggled.connect(self.sharing_changed)
        self.offline_action = menu.addAction("Use metadata offline")
        self.offline_action.setCheckable(True)
        self.offline_action.setChecked(window.controller.metadata_offline)
        self.offline_action.setEnabled(not window.controller.metadata_offline_locked)
        self.offline_action.toggled.connect(self.metadata_offline_changed)
        self.meta_cache = MetaCache()
        self.meta_status = "Direct upstream metadata: local cache ready"
        self._meta_last_event = "No refresh requested"
        self._meta_pending_next_battle = False
        self._meta_battle_key = None
        menu.addAction("Data and sharing status", self.status)
        window.controller.metadataStatus.connect(self.metadata_status)
        window.controller.metadataEvent.connect(self.metadata_event)
        window.controller.presentationChanged.connect(self._track_metadata_battle)
        window.destroyed.connect(self.close)
        if self._auto_connect:
            self._auto_timer.start()
            QTimer.singleShot(0, self._retry_auto_connect)
        if self.hosted.upload_allowed():
            QTimer.singleShot(0, self._auto_upload)
        from .localization import translate_tree
        translate_tree(window)

    def change_language(self, language: str) -> None:
        from ..localization import save_language
        from .localization import install_localization, tr
        from PySide6.QtWidgets import QApplication
        previous = self.window.controller.language
        try:
            save_language(language)
            self.window.controller.set_language(language)
        except (OSError, ValueError, RuntimeError) as exc:
            try:
                save_language(previous)
            except OSError:
                pass
            for action in self.language_group.actions():
                action.setChecked(action.data() == previous)
            QMessageBox.warning(self.window, tr("Language setting"), tr("The language setting could not be changed.") + "\n" + str(exc))
            return
        install_localization(QApplication.instance(), language)
        from .theme import apply_theme
        apply_theme(QApplication.instance())
        for action in self.language_group.actions():
            action.setChecked(action.data() == language)

    def metadata_status(self, message):
        self.meta_status = message
        self.window.statusBar().showMessage(message, 10000)
        mark("metadata_ready", status=message)

    def metadata_event(self, event):
        subject = f"{event.battle_format} {event.species_id}".strip() or "index"
        self._meta_last_event = f"{subject}: {event.phase}" + (f" ({event.detail})" if event.detail else "")
        presentation = self.window.controller.presentation
        if event.phase == "updated" and event.species_id and presentation.match_stage in ("preview", "battle"):
            self._meta_pending_next_battle = True

    def _track_metadata_battle(self, presentation):
        key = (presentation.session_id, presentation.battle_id, presentation.lifecycle_epoch, presentation.format_id)
        if presentation.match_stage in ("preview", "battle") and key != self._meta_battle_key:
            self._meta_battle_key = key
            self._meta_pending_next_battle = False

    def metadata_offline_changed(self, checked):
        prefs = self._preferences()
        prefs["metadata_offline"] = bool(checked)
        try:
            atomic_json(user_root() / "desktop.json", prefs)
            self.window.controller.set_metadata_offline(bool(checked))
        except (OSError, ValueError):
            self.offline_action.blockSignals(True)
            self.offline_action.setChecked(self.window.controller.metadata_offline)
            self.offline_action.blockSignals(False)
            QMessageBox.warning(self.window, "Offline setting", "The metadata setting could not be saved.")

    @staticmethod
    def _age_text(stamp):
        if stamp is None:
            return "no valid records"
        hours = max(0.0, (datetime.now(timezone.utc).timestamp() - stamp) / 3600)
        return f"{hours:.1f} hours ago"

    def status(self):
        endpoint = self.hosted.server or "Not configured yet"
        lines = []
        for battle_format in ("Singles", "Doubles"):
            summary = self.meta_cache.summary(battle_format)
            counts = summary["counts"]
            covered = counts["fresh"] + counts["stale"]
            coverage = (f"{covered}/{summary['available']} species cached"
                        if summary["available"] is not None else f"{covered} species cached (index unavailable)")
            source_stamp = summary["source_timestamps"][-1] if summary["source_timestamps"] else "unknown"
            lines.append(
                f"{battle_format}: {coverage}; {counts['fresh']} fresh, "
                f"{counts['stale']} stale, {counts['negative']} unsupported, {counts['missing']} invalid or expired. "
                f"Oldest retrieval: {self._age_text(summary['oldest_retrieved_at'])}. "
                f"Upstream source timestamp: {source_stamp}. "
                f"Index: {summary['index_status']}. "
                f"Regulation mapping unverified: {summary['unknown_regulation_mappings']}."
            )
        presentation = self.window.controller.presentation
        try:
            battle_format = ("Singles" if presentation.format_id == REGULATION.singles_format else
                             "Doubles" if presentation.format_id == REGULATION.doubles_format else None)
            missing = sorted({chip.species for chip in presentation.chips_them
                              if battle_format and chip.species and self.meta_cache.get(battle_format, normalize_species_id(chip.species), touch=False).entry is None})
        except ValueError:
            missing = []
        if missing:
            lines.append("Missing local priors for visible opponents: " + ", ".join(missing) + ". First-encounter analysis can be incomplete.")
        lines.append(f"Refresh: {self._meta_last_event}.")
        lines.append("New data pending the next battle: " + ("yes" if self._meta_pending_next_battle else "no") + ".")
        lines.append("Network refresh: " + ("offline" if self.window.controller.metadata_offline else "enabled only for live desktop use") + ".")
        lines.append("Retrieval age does not prove the underlying battle data is current.")
        lines.append(f"Optional upload destination: {endpoint}. Automatic sharing of parsed battle text is {'on' if self.hosted.upload_allowed() else 'off'}.")
        lines.append("Sharing sends paired redacted subtitles and machine-readable lines, capped at 8 KiB per finished recording. Full recordings and diagnostic archives stay local. Battle details may still identify a match.")
        body = "<br><br>".join(escape(line) for line in lines)
        box = QMessageBox(self.window)
        box.setWindowTitle("Data and sharing")
        box.setTextFormat(Qt.RichText)
        box.setText("Battle data provided by <a href=\"https://championsbattledata.com\">Pokémon Champions Battle Data</a>. The helper connects directly to its API during live use.<br><br>" + body)
        box.exec()

    def _job(self, name, function):
        if name in self.busy or self.closed:
            return
        self.busy.add(name)
        if name in {"Connecting", "Reconnecting"}:
            self._connection_notice("connecting…", "Opening the read-only LDPlayer connection")
            self.window.statusBar().showMessage(f"{name} to LDPlayer in the background…")
        else:
            self.window.statusBar().showMessage(f"{name}…")
        def run():
            result, error = None, ""
            try:
                result = function()
            except Exception as exc:
                error = str(exc)
            if not self.closed:
                try:
                    self.completed.emit(name, result, error)
                except RuntimeError:
                    pass
        threading.Thread(target=run, daemon=True, name=f"helper-{name}").start()

    def _complete(self, name, result, error):
        self.busy.discard(name)
        if self.closed:
            return
        if name in {"Connecting", "Reconnecting"} and self._connection_cancelled:
            return
        if error:
            if name == "Reporting bug":
                self.bug_report_tab.complete(error="Bug report could not be sent. Try again later.")
                return
            if name == "Uploading":
                self.window.statusBar().showMessage("Automatic upload unavailable; will retry next scan", 10000)
                return
            if name in {"Connecting", "Reconnecting"} and self._auto_connect:
                if name == "Reconnecting":
                    self.disconnect()
                    self._auto_connect = True
                    self._auto_timer.start()
                message = (
                    "Waiting for LDPlayer… retrying in about 5 seconds"
                    if "No usable ADB device" in error
                    else f"Connection unavailable; retrying in about 5 seconds: {error.splitlines()[0]}"
                )
                self.window.statusBar().showMessage(message)
                self._connection_notice("waiting; retrying", message)
                return
            if name == "Reconnecting":
                self.disconnect()
            if name == "Connecting":
                self._auto_timer.stop()
            QMessageBox.warning(self.window, name, error)
            self.window.statusBar().showMessage(f"{name} failed", 10000)
            if name in {"Connecting", "Reconnecting"}:
                self._connection_notice("failed", error.splitlines()[0])
        elif name in {"Connecting", "Reconnecting"}:
            self._auto_timer.stop()
            if name == "Reconnecting" and result != self.owned_session:
                # Another owner supplied the replacement while we were waiting.
                self.owned_session = None
            self.window.controller.open_direct_follow(result)
            self.window.statusBar().showMessage("Reader reconnected" if name == "Reconnecting" else "Connected to LDPlayer", 10000)
            self._connection_notice("connected", "Following the read-only LDPlayer reader")
            if self.owned_session is not None:
                self._reader_timer.start()
            mark("reader_connected")
        elif name == "Uploading":
            if result.uploaded:
                self.window.statusBar().showMessage(f"Automatically uploaded {result.uploaded} finished recording(s)", 10000)
            elif result.failed:
                self.window.statusBar().showMessage("Automatic upload failed; will retry later", 10000)
        elif name == "Reporting bug":
            self.bug_report_tab.complete(receipt=result)
            self.window.statusBar().showMessage("Bug report sent", 10000)
        else:
            self.window.statusBar().showMessage("Battle log uploaded", 10000)

    def _connection_notice(self, state: str, detail: str) -> None:
        self.connection_notice.setText(f"LDPlayer: {state}")
        self.connection_notice.setToolTip(detail)

    @staticmethod
    def _has_saved_team() -> bool:
        return (imported_team_file().is_file() or
                any(own_team_file(format_id).is_file() for format_id in
                    (REGULATION.singles_format, REGULATION.doubles_format)))

    def _preferences(self):
        try:
            return read_json(user_root() / "desktop.json", 16384)
        except (OSError, ValueError):
            return {}

    def settings(self):
        prefs = self._preferences()
        dialog = QDialog(self.window)
        dialog.setWindowTitle("LDPlayer connection")
        form = QFormLayout(dialog)
        adb = QLineEdit(str(find_ldplayer_adb(prefs.get("adb")) or prefs.get("adb") or ""))
        adb.setPlaceholderText("Select LDPlayer's adb.exe")
        form.addRow("LDPlayer adb.exe path", adb)
        browse = QPushButton("Browse for adb.exe…", dialog)
        browse.clicked.connect(lambda: adb.setText(QFileDialog.getOpenFileName(
            dialog, tr("Find LDPlayer adb.exe"), adb.text(), tr("ADB executable (adb.exe);;All files (*)")
        )[0] or adb.text()))
        form.addRow(browse)
        note = QLabel("The helper selects the LDPlayer instance with Champions open automatically.", dialog)
        note.setWordWrap(True)
        form.addRow(note)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        form.addRow(buttons)
        if dialog.exec() == QDialog.Accepted:
            if not Path(adb.text().strip()).is_file():
                QMessageBox.warning(self.window, "Connection settings", "Choose the adb.exe inside your LDPlayer installation.")
                return
            prefs.update({"adb": adb.text().strip()})
            prefs.pop("serial", None)
            atomic_json(user_root() / "desktop.json", prefs)

    def show_setup(self):
        if self.closed:
            return
        dialog = QDialog(self.window)
        dialog.setWindowTitle("Set up Battle helper")
        dialog.resize(460, 340)
        layout = QVBoxLayout(dialog)
        instructions = QLabel(
            "1. Copy your Champions team and paste it.\n"
            "2. Open Champions in LDPlayer and check its ADB path if needed.\n"
            "3. Connect to LDPlayer before battling.\n\n"
            "After a team is saved, future launches try to connect automatically."
        )
        instructions.setWordWrap(True)
        layout.addWidget(instructions)
        status = QLabel(dialog)
        layout.addWidget(status)
        share = QCheckBox("Agree to share your battle data to help improve helper", dialog)
        share.setChecked(self.hosted.upload_allowed())
        share.setEnabled(bool(self.hosted.server))
        layout.addWidget(share)
        if self.hosted.server:
            disclosure = QLabel(
                "New finished recordings only: up to 8 KiB of parsed battle text per recording, "
                "in readable and machine-readable form. Screenshots and raw observations stay local. "
                "Names are redacted where recognized, but team choices may identify a match. "
                f"Destination: {self.hosted.server}", dialog)
            disclosure.setTextFormat(Qt.PlainText)
            disclosure.setWordWrap(True)
            layout.addWidget(disclosure)
        if not self.hosted.server:
            unavailable = QLabel("Battle data sharing is unavailable until an upload server is configured.", dialog)
            unavailable.setWordWrap(True)
            layout.addWidget(unavailable)

        def update_status():
            found = [label for label, format_id in (("Singles", REGULATION.singles_format),
                                                     ("Doubles", REGULATION.doubles_format))
                     if own_team_file(format_id).is_file()]
            if imported_team_file().is_file():
                found.append("auto-matched")
            status.setText("Saved team: " + (", ".join(found) if found else "none yet"))

        update_status()
        paste = QPushButton("Paste my team…", dialog)
        saved = QPushButton("Saved teams…", dialog)
        emulator = QPushButton("Emulator settings…", dialog)
        connect = QPushButton("Connect to LDPlayer", dialog)
        later = QPushButton("Later", dialog)
        paste.clicked.connect(lambda: (self.import_team(), update_status()))
        saved.clicked.connect(lambda: (self.show_saved_teams(), update_status()))
        emulator.clicked.connect(self.settings)

        start_requested = False

        def start_connection():
            nonlocal start_requested
            if not self._has_saved_team():
                QMessageBox.information(dialog, "Import your team", "Paste your team first.")
                return
            start_requested = True
            dialog.accept()

        connect.clicked.connect(start_connection)
        later.clicked.connect(dialog.accept)
        for button in (paste, saved, emulator, connect, later):
            layout.addWidget(button)
        accepted = dialog.exec() == QDialog.Accepted
        prefs = self._preferences()
        if prefs.get("setup_prompt_seen") is not True:
            prefs["setup_prompt_seen"] = True
            try:
                atomic_json(user_root() / "desktop.json", prefs)
            except OSError:
                QMessageBox.warning(self.window, "Setup", "Setup preference could not be saved. The guide may appear again next time.")
        if accepted:
            if share.isChecked() != self.hosted.upload_allowed():
                self._save_sharing_choice(share.isChecked())
            if start_requested:
                self.connect_live()

    def import_team(self, format_id=None):
        target = format_id if isinstance(format_id, str) else None
        format_label = ("Singles" if target == REGULATION.singles_format else
                        "Doubles" if target == REGULATION.doubles_format else "Champions")
        dialog = QDialog(self.window)
        dialog.setWindowTitle(f"Paste my {format_label} team")
        dialog.resize(560, 480)
        layout = QVBoxLayout(dialog)
        label = QLabel("Copy your Champions team export, then paste it below.\n"
                       "EVs in a Champions export are read as Champions stat points.")
        label.setWordWrap(True)
        layout.addWidget(label)
        editor = QTextEdit(dialog)
        editor.setPlaceholderText("Paste the full team here (Ctrl+V)…")
        editor.setAcceptRichText(False)
        layout.addWidget(editor)
        buttons = QDialogButtonBox(QDialogButtonBox.Save | QDialogButtonBox.Cancel, parent=dialog)
        buttons.button(QDialogButtonBox.Save).setText("Import team")
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        from ..team_import import save_champions_team_paste
        while dialog.exec() == QDialog.Accepted:
            try:
                members = save_champions_team_paste(editor.toPlainText(), target)
            except (ValueError, OSError, RuntimeError) as exc:
                QMessageBox.warning(dialog, "Team import", str(exc))
                continue
            QMessageBox.information(self.window, "Team imported",
                                    f"Saved {len(members)} {format_label} team members. "
                                    "The live helper will match the saved team on its next update.")
            return True
        return False

    def show_saved_teams(self):
        """Review, replace, or remove saved teams and the auto-matched import."""
        from ..own_teams import archive_own_team_paste
        from ..spec import load_team_paste

        dialog = QDialog(self.window)
        dialog.setWindowTitle("Saved teams")
        layout = QVBoxLayout(dialog)
        for label, format_id in (("Auto-matched", None),
                                 ("Singles", REGULATION.singles_format),
                                 ("Doubles", REGULATION.doubles_format)):
            path = imported_team_file() if format_id is None else own_team_file(format_id)
            description = QLabel(dialog)
            description.setWordWrap(True)

            def refresh(path=path, label=label, description=description):
                if not path.is_file():
                    description.setText(f"{label}: no team saved")
                    return
                try:
                    members, _ = load_team_paste(path)
                    names = ", ".join(member.species for member in members)
                except (OSError, ValueError):
                    names = "unreadable team file"
                description.setText(f"{label}: {names}")

            refresh()
            layout.addWidget(description)
            replace = QPushButton(f"Replace {label} team…", dialog)
            replace.clicked.connect(lambda _checked=False, fmt=format_id, update=refresh:
                                    (self.import_team(fmt), update()))
            layout.addWidget(replace)
            remove = QPushButton(f"Remove {label} team", dialog)

            def remove_team(_checked=False, path=path, label=label, update=refresh):
                if not path.is_file():
                    return
                if QMessageBox.question(dialog, "Remove saved team?",
                                        f"Remove the current {label} team? A copy will remain in team history.",
                                        QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                    return
                try:
                    archive_own_team_paste(path)
                    path.unlink()
                except OSError as exc:
                    QMessageBox.warning(dialog, "Saved teams", str(exc))
                update()

            remove.clicked.connect(remove_team)
            layout.addWidget(remove)
        done = QDialogButtonBox(QDialogButtonBox.Close, parent=dialog)
        done.rejected.connect(dialog.reject)
        layout.addWidget(done)
        dialog.exec()

    def connect_live(self):
        if "Connecting" in self.busy or "Reconnecting" in self.busy:
            QMessageBox.information(self.window, "LDPlayer connection", "Already connecting to LDPlayer. The connection runs in the background; watch the LDPlayer notice at the bottom of the window.")
            return
        if self.window.controller.source_kind == "live":
            return
        if not self._has_saved_team():
            QMessageBox.information(self.window, "Import your team", "Use Helper → Paste my team before connecting.")
            return
        prefs = self._preferences()
        with self._ownership_lock:
            self._connection_cancelled = False
        from ..live_session import ensure_live_journal
        adb = find_ldplayer_adb(prefs.get("adb"))
        if adb is None:
            if self._auto_connect:
                # Auto-connect retries every 5 s; a modal here would stack up while LDPlayer is absent.
                message = "Waiting for LDPlayer… adb.exe not found; set it under Helper → Emulator settings"
                self.window.statusBar().showMessage(message)
                self._connection_notice("waiting; retrying", message)
                return
            QMessageBox.warning(self.window, "LDPlayer connection", "LDPlayer's adb.exe was not found. Open Helper → Emulator settings and browse to adb.exe in your LDPlayer folder.")
            return
        self._job("Connecting", lambda: ensure_live_journal(
            diagnostics=self.profile.reader_diagnostics, require_matching_profile=True,
            adb=adb, serial=prefs.get("serial") or "emulator-5554",
            owner_pid=os.getpid(), on_started=self._claim_started_reader,
        ))

    def _retry_auto_connect(self):
        if self.closed or not self._auto_connect or self.window.controller.source_kind == "live":
            return
        if "Connecting" in self.busy or "Reconnecting" in self.busy:
            return
        if not self._has_saved_team():
            self._auto_timer.stop()
            self._auto_connect = False
            self.window.statusBar().showMessage("Paste your team, then choose Helper → Connect to LDPlayer")
            self._connection_notice("setup needed", "Paste a team before connecting")
            return
        self.connect_live()

    def _claim_started_reader(self, session: Path) -> None:
        with self._ownership_lock:
            cancelled = self.closed or self._connection_cancelled
            if not cancelled:
                self.owned_session = session
        if cancelled:
            (session / "stop.request").touch()

    def _check_owned_reader(self):
        session = self.owned_session
        if self.closed or session is None or "Reconnecting" in self.busy:
            return
        from ..live_session import owned_reader_running
        if owned_reader_running(session):
            return
        self._reader_timer.stop()
        with self._ownership_lock:
            self._connection_cancelled = False
        self._job("Reconnecting", lambda: self._restart_owned_reader(session))

    def _restart_owned_reader(self, old_session: Path) -> Path:
        from ..live_session import ensure_live_journal, wait_for_owned_reader_exit

        (old_session / "stop.request").touch()
        if not wait_for_owned_reader_exit(old_session):
            raise RuntimeError("The previous reader has not exited. Disconnect and retry once it closes.")
        prefs = self._preferences()
        adb = find_ldplayer_adb(prefs.get("adb"))
        if adb is None:
            raise RuntimeError("LDPlayer's adb.exe was not found. Choose it under Helper → Emulator settings.")

        return ensure_live_journal(
            diagnostics=self.profile.reader_diagnostics, require_matching_profile=True,
            adb=adb, serial=prefs.get("serial") or "emulator-5554",
            owner_pid=os.getpid(), on_started=self._claim_started_reader,
        )

    def cleanup_logs(self):
        if not standalone() or self.busy:
            QMessageBox.information(self.window, "Recording cleanup", "Cleanup is available in the portable app when no connection or upload is in progress.")
            return
        if QMessageBox.question(self.window, "Clean up recordings?", "Remove finished recordings older than 30 days or exceeding a 1 GiB total? The newest two finished recordings and all active recordings are kept.", QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        from ..retention import prune_finished
        from ..live_session import LIVE_LOGS
        count = prune_finished(LIVE_LOGS)
        self.window.statusBar().showMessage(f"Removed {count} old finished recordings", 10000)

    def disconnect(self):
        self._reader_timer.stop()
        self._auto_timer.stop()
        self._auto_connect = False
        self._connection_notice("disconnected", "Connection stopped for this run")
        with self._ownership_lock:
            self._connection_cancelled = True
            session, self.owned_session = self.owned_session, None
        if session is not None:
            (session / "stop.request").touch()
        # Clear the GUI feed even when it was shared, without stopping its owner.
        from ..observation_adapter import SpecSnapshotSource
        from ..dex import get_dex
        self.window.controller._install_source(SpecSnapshotSource([], get_dex()), "none")

    def sharing_changed(self, checked):
        if checked:
            if not self.hosted.server:
                QMessageBox.information(self.window, "Server not configured", "Log sharing will be available after the hosted server is configured. Your logs remain local.")
                checked = False
            elif QMessageBox.question(self.window, "Battle data sharing",
                "Agree to share your battle data to help improve helper?\n\n"
                "New finished recordings only. Each upload contains parsed battle text in readable "
                "and machine-readable form, capped at 8 KiB. Screenshots and raw observations stay "
                "local. Redaction may miss names, and team choices may identify a match.\n\n"
                f"Destination: {self.hosted.server}",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                checked = False
        self._save_sharing_choice(checked)

    def _save_sharing_choice(self, checked: bool):
        try:
            self.hosted.set_upload_allowed(checked)
        except (ValueError, OSError):
            checked = self.hosted.upload_allowed()
            QMessageBox.warning(self.window, "Sharing setting could not be saved", "The setting could not be written to disk. Sharing is disabled for this session if you turned it off; check the setting again after restarting.")
        self.sharing.blockSignals(True)
        self.sharing.setChecked(checked)
        self.sharing.blockSignals(False)
        if checked:
            self._auto_upload()

    def _auto_upload(self):
        if not self.closed and self.hosted.upload_allowed():
            self._job("Uploading", self.auto_uploader.scan_once)

    def _send_bug_report(self, message: str):
        if not self.closed:
            self._job("Reporting bug", lambda: self.hosted.send_bug_report(message))

    def close(self, *_):
        self._reader_timer.stop()
        self._auto_timer.stop()
        self._upload_timer.stop()
        with self._ownership_lock:
            self.closed = True
            self._connection_cancelled = True
            session, self.owned_session = self.owned_session, None
        if session is not None:
            try:
                (session / "stop.request").touch()
            except OSError:
                pass
