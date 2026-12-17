"""Native companion behavior tests. Skipped when PySide6 is not installed."""

from __future__ import annotations

from dataclasses import replace
import os
from types import SimpleNamespace

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")

from PySide6.QtWidgets import QApplication, QComboBox, QLabel, QPushButton, QScrollArea, QSizePolicy
from PySide6.QtCore import Qt

from src.battle_helper.contracts import BattleSnapshot, FieldConditions, FieldEffect, Phase, Provenance, observed
from src.battle_helper.results import (
    AnalysisSnapshot,
    CandidateDamage,
    KoAssessment,
    MoveDamageResult,
    RollDistribution,
    SpeedProfile,
    SpeedRelationship,
    SpeedView,
)
from src.battle_helper.stats import hp_observed_exact, hp_observed_percent
from src.battle_helper.ui.controller import HelperController
from src.battle_helper.ui.main_window import CompanionWindow
from src.battle_helper.ui.overlay import CompactOverlay
from src.battle_helper.ui.presentation import (
    DamageCellView,
    BundleView,
    ThreatRowView,
    build_presentation,
    synthetic_assumed_mega,
    synthetic_engine_failure,
    synthetic_stale_live,
)
from src.battle_helper.mega_scenarios import MegaChoice
from src.battle_helper.ui.theme import apply_theme
from config.regulation import REGULATION


def _snow_snapshot() -> BattleSnapshot:
    return BattleSnapshot(
        battle_id="recorded_20260913_ac4b01d4",
        session_id="20260913_230154_ac4b01d4",
        sequence=73,
        format_id=REGULATION.doubles_format,
        source="reviewed_recording",
        mons={
            "us:0": _mon("us:0", "us", "A", "Milotic", hp=hp_observed_exact(202, 202)),
            "us:1": _mon("us:1", "us", "B", "Incineroar", hp=hp_observed_exact(200, 200)),
            "them:0": _mon("them:0", "them", "A", "Milotic", hp=hp_observed_percent(100)),
            "them:1": _mon(
                "them:1", "them", "B", "Ninetales-Alola", hp=hp_observed_percent(100), display="Ninetales"
            ),
        },
        actives={
            ("us", "A"): "us:0",
            ("us", "B"): "us:1",
            ("them", "A"): "them:0",
            ("them", "B"): "them:1",
        },
        field_conditions=FieldConditions(
            weather=FieldEffect(effect_id="snowscape", remaining_turns=5, provenance=Provenance.OBSERVED)
        ),
        turn=observed(1, field_name="turn"),
    )


def _mon(entity_id, side, slot, species, *, hp=None, display=""):
    from src.battle_helper.contracts import PokemonState

    return PokemonState(
        entity_id=entity_id,
        side=side,
        slot=slot,
        species=observed(species, entity_id=entity_id, field_name="species"),
        hp=observed(hp or hp_observed_percent(100), entity_id=entity_id, field_name="hp"),
        display_name=display,
    )


def test_replay_bookmark_control_seeks_compact_step(window, monkeypatch):
    from src.battle_helper.direct_ingress import ReplayBookmark

    window.controller.source_kind = "replay"
    window.controller.source = SimpleNamespace(bookmarks=(ReplayBookmark(3, "Battle start"),))
    sought = []
    monkeypatch.setattr(window.controller, "seek", sought.append)
    presentation = replace(window.controller.presentation, source_kind="replay",
                           source_generation=9, replay_count=10, replay_index=1)
    window._sync_replay_controls(presentation)
    assert window._replay_jumps.itemData(1) == 3
    window._replay_jumps.activated.emit(1)
    assert sought == [3]
    assert window._replay_jumps.currentIndex() == 0


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    apply_theme(app)
    return app


@pytest.fixture
def window(qapp):
    controller = HelperController(start_worker=False)
    widget = CompanionWindow(controller)
    yield widget
    widget.close()


def _analysis_with_damage():
    snapshot = _snow_snapshot()
    rolls = RollDistribution(rolls=tuple(range(21, 37)), max_hp=150)
    throat = MoveDamageResult(
        attacker_id="us:1",
        attacker_label="Incineroar",
        target_id="them:1",
        target_label="Ninetales",
        move_id="throatchop",
        move_label="Throat Chop",
        move_type="Dark",
        target_scope="single",
        selected=CandidateDamage(
            candidate_id="ingame_0",
            candidate_label="in-game spreads #1",
            provenance=Provenance.META_ASSUMPTION,
            distribution=rolls,
        ),
        envelope_percent=(14.0, 17.3),
        ko=KoAssessment(
            possible=True,
            probability=0.24,
            probability_basis="weighted_candidates",
            candidate_coverage=0.052,
            coverage_unit="joint_pairs",
        ),
        status_move=False,
    )
    protect = MoveDamageResult(
        attacker_id="us:0",
        attacker_label="Milotic",
        target_id="them:0",
        target_label="Milotic",
        move_id="protect",
        move_label="Protect",
        target_scope="self",
        status_move=True,
    )
    profiles = (
        SpeedProfile("us:0", "Milotic", "us", "A", effective_speed=103, provenance=Provenance.OWN_TEAM_PROFILE),
        SpeedProfile("us:1", "Incineroar", "us", "B", effective_speed=96, provenance=Provenance.OWN_TEAM_PROFILE),
        SpeedProfile(
            "them:0", "Milotic", "them", "A",
            effective_speed_interval=(101, 115),
            provenance=Provenance.META_ASSUMPTION,
        ),
        SpeedProfile("them:1", "Ninetales", "them", "B", effective_speed=177, provenance=Provenance.META_ASSUMPTION),
    )
    relationships = (
        SpeedRelationship("us:0", "them:0", "A", "A", "uncertain", tie_possible=True),
        SpeedRelationship("us:0", "them:1", "A", "B", "slower"),
        SpeedRelationship("us:1", "them:0", "B", "A", "slower"),
        SpeedRelationship("us:1", "them:1", "B", "B", "slower"),
    )
    analysis = AnalysisSnapshot(
        outgoing=(throat, protect),
        speed=SpeedView(profiles=profiles, relationships=relationships),
    )
    return build_presentation(snapshot=snapshot, analysis=analysis, source_kind="recorded")


def test_same_named_milotics_are_unambiguous_in_the_window(window, qapp):
    presentation = _analysis_with_damage()
    window.apply_presentation(presentation)
    qapp.processEvents()
    assert "Your A · Milotic" in window._our_a.title.text()
    assert "Opp. A · Milotic" in window._opp_a.title.text()
    assert "Ninetales (Alola)" in window._opp_b.title.text()
    assert window._our_a.title.text() != window._opp_a.title.text()


def test_speed_line_shows_four_pokemon_icons(window, qapp):
    window.apply_presentation(_analysis_with_damage())
    qapp.processEvents()
    markers = window._speed_line.markers() if window._speed_line is not None else {}
    assert len(markers) == 4
    labels = {label.text() for label in window._speed_line._value_labels.values()}
    assert any("103" in text for text in labels)
    assert any("101–115" in text or "101-115" in text for text in labels)
    for button in markers.values():
        assert not getattr(button, "_badge", "")


def test_scroll_hides_unpinned_reference_card(window, qapp):
    window.apply_presentation(_analysis_with_damage())
    qapp.processEvents()
    host = window._reference_host
    assert host is not None
    host._pending_id = "us:0"
    host._anchor = window._our_a
    host._show_pending()
    qapp.processEvents()
    assert host.is_open()
    host.note_scroll()
    qapp.processEvents()
    assert not host.is_open()
    host.pin("us:0", window._our_a)
    qapp.processEvents()
    assert host.is_open()
    host.note_scroll()
    qapp.processEvents()
    assert host.is_open()


def test_rebuild_ignores_synthetic_hover_until_the_pointer_moves(window, qapp):
    from PySide6.QtCore import QEvent, QPoint, QPointF
    from PySide6.QtGui import QMouseEvent

    window.apply_presentation(_analysis_with_damage())
    qapp.processEvents()
    host = window._reference_host
    assert host is not None
    assert window._our_a.property("referenceEntityId")
    assert host.eventFilter(window._our_a, QEvent(QEvent.Type.Enter)) is False
    assert not host._hover.isActive()
    assert not host.is_open()
    anchor = host._hover_anchor
    assert anchor is not None
    moved = QMouseEvent(
        QEvent.Type.MouseMove,
        QPointF(1, 1),
        QPointF(anchor + QPoint(40, 0)),
        Qt.MouseButton.NoButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )
    host.eventFilter(window._our_a, moved)
    assert host._hover_armed
    assert host._hover.isActive()


def test_attacker_switch_and_status_are_not_zero_damage(window, qapp):
    from PySide6.QtWidgets import QLabel, QPushButton

    presentation = _analysis_with_damage()
    window.controller.select_attacker("us:1")
    window.apply_presentation(presentation)
    qapp.processEvents()
    texts = [widget.text() for widget in window.findChildren(QLabel) + window.findChildren(QPushButton)]
    assert any("Throat Chop" in text for text in texts)
    window._choose_attacker("us:0")
    qapp.processEvents()
    texts = [widget.text() for widget in window.findChildren(QLabel) + window.findChildren(QPushButton)]
    assert any("Protect" in text for text in texts)
    assert any(text.startswith("Status") for text in texts)
    assert not any(text.strip() in {"0", "0%", "0.0%"} for text in texts)


def test_minimum_width_and_default_width(window, qapp):
    window.resize(480, 860)
    assert window.width() == 480
    window.resize(420, 620)
    qapp.processEvents()
    assert window.width() == 420
    assert window.minimumWidth() <= 420


def test_engine_failure_retains_board(window, qapp):
    window.apply_presentation(synthetic_engine_failure())
    qapp.processEvents()
    assert not window._engine_banner.isHidden()
    assert "engine" in window._engine_banner.text().lower()
    assert "Milotic" in window._our_a.title.text()


def test_stale_live_drops_current_language(window, qapp):
    window.apply_presentation(synthetic_stale_live())
    qapp.processEvents()
    assert "not current" in window._footer_left.text().lower() or window._badge.text() == "Live"


def test_compact_overlay_does_not_auto_pick_max_damage(qapp):
    overlay = CompactOverlay()
    overlay.apply_presentation(_analysis_with_damage(), inspected_cell_id="")
    qapp.processEvents()
    assert "Select a move in companion" in overlay._move.text()
    overlay.close()


def test_reference_card_pins_from_keyboard_and_escape_dismisses(window, qapp):
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QKeyEvent
    from src.battle_helper.ui.presentation import synthetic_assumed_mega

    presentation = _analysis_with_damage()
    window.apply_presentation(presentation)
    qapp.processEvents()
    host = window._reference_host
    assert host is not None
    host.pin("us:0", window._our_a)
    qapp.processEvents()
    assert host.is_open()
    ours = host.card
    assert "Milotic" in ours._title.text()
    them = presentation.reference_for("them:0")
    host.pin("them:0", window._opp_a)
    qapp.processEvents()
    assert them is not None
    assert host.card.reference_key == them.reference_key
    event = QKeyEvent(QEvent.Type.KeyPress, Qt.Key_Escape, Qt.NoModifier)
    host.eventFilter(window, event)
    qapp.processEvents()
    assert not host.is_open()
    mega = synthetic_assumed_mega()
    window.apply_presentation(mega)
    qapp.processEvents()
    host.pin(mega.chips_them[0].entity_id, window._opp_a)
    qapp.processEvents()
    assert "Assumed Mega" in host.card._mega.text()


def test_reference_card_stays_open_across_live_refresh(window, qapp):
    presentation = _analysis_with_damage()
    window.apply_presentation(presentation)
    qapp.processEvents()
    host = window._reference_host
    assert host is not None
    host.pin("them:1", window._opp_b)
    qapp.processEvents()
    assert host.is_open()
    key = host.card.reference_key
    window.apply_presentation(presentation)
    qapp.processEvents()
    assert host.is_open()
    assert host.card.reference_key == key
    assert "Ninetales" in host.card._title.text()


def test_compact_overlay_stays_click_through_until_layout_mode(qapp):
    overlay = CompactOverlay()
    overlay.apply_presentation(_analysis_with_damage(), inspected_cell_id="")
    qapp.processEvents()
    assert overlay.layout_mode is False
    assert overlay.testAttribute(Qt.WA_TransparentForMouseEvents)
    overlay._reference_host.pin("us:0", overlay)
    qapp.processEvents()
    assert not overlay._reference_host.is_open()
    overlay.set_layout_mode(True)
    qapp.processEvents()
    assert overlay.layout_mode is True
    assert not overlay.testAttribute(Qt.WA_TransparentForMouseEvents)
    overlay._reference_host.pin("us:0", overlay)
    qapp.processEvents()
    assert overlay._reference_host.is_open()
    overlay.set_layout_mode(False)
    qapp.processEvents()
    assert overlay.testAttribute(Qt.WA_TransparentForMouseEvents)
    assert not overlay._reference_host.is_open()
    overlay.close()


def test_unslotted_hp_chips_fill_companion_and_compact(window, qapp):
    from src.battle_helper.contracts import Coverage, PokemonState, observed

    snapshot = BattleSnapshot(
        battle_id="direct",
        session_id="direct",
        sequence=18,
        format_id=REGULATION.doubles_format,
        source="direct_reader",
        mons={
            "us:unslotted:0": PokemonState(
                entity_id="us:unslotted:0",
                side="us",
                slot=None,
                species=observed("Milotic", entity_id="us:unslotted:0", field_name="species"),
                hp=observed(hp_observed_exact(180, 202), entity_id="us:unslotted:0", field_name="hp"),
            )
        },
        actives={},
        coverage=Coverage(fields_missing=("player_slots_unresolved",)),
    )
    presentation = build_presentation(snapshot=snapshot, source_kind="live", source_name="direct_reader")
    window.apply_presentation(presentation)
    qapp.processEvents()
    assert "Milotic" in window._our_a.title.text()
    assert "180 / 202 HP" in window._our_a.meta.text()
    assert "Field slots unresolved" in window._our_b.title.text()
    overlay = CompactOverlay()
    overlay.apply_presentation(presentation, inspected_cell_id="")
    qapp.processEvents()
    assert "Milotic" in overlay._target_a.text()
    assert "180 / 202 HP" in overlay._target_a.text()
    overlay.close()


def test_unslotted_opponent_chips_fill_companion(window, qapp):
    from src.battle_helper.contracts import Coverage, PokemonState, observed

    snapshot = BattleSnapshot(
        battle_id="direct",
        session_id="direct",
        sequence=18,
        format_id=REGULATION.doubles_format,
        source="direct_reader",
        mons={
            "us:0": _mon("us:0", "us", "A", "Milotic", hp=hp_observed_exact(202, 202)),
            "them:unslotted:0": PokemonState(
                entity_id="them:unslotted:0",
                side="them",
                slot=None,
                species=observed("Metagross", entity_id="them:unslotted:0", field_name="species"),
                hp=observed(hp_observed_percent(100), entity_id="them:unslotted:0", field_name="hp"),
            ),
        },
        actives={("us", "A"): "us:0"},
        coverage=Coverage(),
    )
    presentation = build_presentation(snapshot=snapshot, source_kind="live", source_name="direct_reader")
    window.apply_presentation(presentation)
    qapp.processEvents()
    assert "Metagross" in window._opp_a.title.text()
    assert "Field slots unresolved" in window._opp_b.title.text()
    overlay = CompactOverlay()
    overlay.apply_presentation(presentation, inspected_cell_id="")
    qapp.processEvents()
    assert "Metagross" in overlay._target_b.text()
    overlay.close()


def test_companion_keeps_scroll_across_refresh(window, qapp):
    from PySide6.QtCore import QEventLoop, QTimer

    presentation = _analysis_with_damage()
    window.resize(420, 360)
    window.show()
    window.apply_presentation(presentation)
    qapp.processEvents()
    bar = window._scroll.verticalScrollBar()
    if bar.maximum() <= 0:
        window.resize(420, 220)
        qapp.processEvents()
    target = min(120, bar.maximum())
    if target <= 0:
        pytest.skip("companion content was not tall enough to scroll")
    bar.setValue(target)
    qapp.processEvents()
    assert bar.value() == target
    window.apply_presentation(presentation)
    loop = QEventLoop()
    QTimer.singleShot(80, loop.quit)
    loop.exec()
    qapp.processEvents()
    assert bar.value() == target


def test_companion_holds_expanded_tab_height_until_battle_end(window, qapp):
    battle = replace(
        _analysis_with_damage(), session_id="session", battle_id="battle",
        lifecycle_epoch=1, match_stage="battle", fingerprint="full",
    )
    window.apply_presentation(battle)
    qapp.processEvents()
    expanded = window._tabs_widget.minimumHeight()
    window._tabs_widget.setCurrentIndex(2)
    qapp.processEvents()
    sets_height = window._tabs_widget.minimumHeight()
    assert sets_height < expanded
    window._tabs_widget.setCurrentIndex(0)
    qapp.processEvents()
    assert window._tabs_widget.minimumHeight() >= expanded
    sparse = replace(
        battle, fingerprint="sparse", damage_by_attacker={},
        threats_by_defender={}, speed_cells=(), speed_values=(),
    )
    window.apply_presentation(sparse)
    qapp.processEvents()
    assert window._tabs_widget.minimumHeight() >= expanded
    assert window._expanded_tab_heights[0] >= expanded
    window.apply_presentation(replace(sparse, match_stage="ended", fingerprint="ended"))
    qapp.processEvents()
    assert window._expanded_battle_key is None
    assert window._expanded_tab_heights == {}
    assert window._content_root.minimumHeight() == 0


def test_post_battle_view_hides_old_sections_and_restores_next_battle(window, qapp):
    battle = replace(_analysis_with_damage(), match_stage="battle")
    window.show()
    window.apply_presentation(battle)
    qapp.processEvents()
    assert any(section.isVisible() for section in window._battle_sections)

    ended = build_presentation(
        snapshot=replace(_snow_snapshot(), match_stage="ended"), source_kind="live",
    )
    window.apply_presentation(ended)
    qapp.processEvents()
    assert window._end_notice.isVisible()
    assert window._end_spacer.isVisible()
    assert all(not section.isVisible() for section in window._battle_sections)
    assert not window._inspector_frame.isVisible()
    assert not window._footer_right.isVisible()

    window.apply_presentation(battle)
    qapp.processEvents()
    assert not window._end_notice.isVisible()
    assert not window._end_spacer.isVisible()
    assert any(section.isVisible() for section in window._battle_sections)


def test_controller_clears_same_fingerprint_when_stage_ends(qapp):
    from src.battle_helper.observation_adapter import SourceHealth

    active_snapshot = replace(_snow_snapshot(), match_stage="battle")
    ended_snapshot = replace(active_snapshot, match_stage="ended")

    class EndedSource:
        index = 0

        def latest(self):
            return SimpleNamespace(snapshot=ended_snapshot, issues=())

        def health(self):
            return SourceHealth(source="reader", connected=True, sequence=ended_snapshot.sequence)

        def __len__(self):
            return 1

    controller = HelperController(start_worker=False)
    controller.source = EndedSource()
    controller.source_kind = "live"
    controller._presentation = build_presentation(
        snapshot=active_snapshot, analysis=AnalysisSnapshot(), source_kind="live",
    )
    controller._last_identity = controller._presentation.board_identity
    assert controller._last_identity == (
        active_snapshot.session_id, active_snapshot.battle_id,
        active_snapshot.lifecycle_epoch, ended_snapshot.context_fingerprint(),
    )
    controller._request_current(clear_candidate=False)
    assert controller._presentation.match_stage == "ended"
    assert controller._presentation.chips_us == ()
    assert controller._presentation.analysis is None


def test_reconnected_reader_does_not_inherit_previous_battle_height(window, qapp):
    battle = replace(
        _analysis_with_damage(), source_generation=1,
        session_id="old-reader", battle_id="battle", lifecycle_epoch=1,
        match_stage="battle", fingerprint="full",
    )
    window.apply_presentation(battle)
    qapp.processEvents()
    assert window._expanded_battle_key is not None
    assert window._expanded_tab_heights

    waiting = replace(
        battle, source_generation=2, session_id="new-reader", battle_id="",
        match_stage="waiting", fingerprint="waiting", damage_by_attacker={},
        threats_by_defender={}, speed_cells=(), speed_values=(),
    )
    window.apply_presentation(waiting)
    qapp.processEvents()
    assert window._expanded_battle_key is None
    assert window._expanded_tab_heights == {}
    assert window._content_root.minimumHeight() == 0


def test_helper_ui_instance_lock_prevents_duplicate_windows(tmp_path, qapp):
    from src.battle_helper.ui.app import _instance_lock

    path = tmp_path / "helper.lock"
    first = _instance_lock(path)
    assert first is not None
    assert _instance_lock(path) is None
    first.unlock()
    again = _instance_lock(path)
    assert again is not None
    again.unlock()


def test_live_ui_without_adb_keeps_waiting_without_popup(window, qapp, monkeypatch, tmp_path):
    from src.battle_helper import live_session
    from src.battle_helper.runtime import STANDARD_PROFILE
    from src.battle_helper.ui import desktop_services

    team = tmp_path / "team.txt"
    team.write_text("team", encoding="utf-8")
    monkeypatch.setattr(desktop_services, "own_team_file", lambda _format_id: team)
    monkeypatch.setattr(desktop_services, "find_ldplayer_adb", lambda _configured=None: None)
    warnings = []
    monkeypatch.setattr(desktop_services.QMessageBox, "warning", lambda *args: warnings.append(args))
    attempts = []
    monkeypatch.setattr(live_session, "ensure_live_journal", lambda **_kwargs: attempts.append(True))
    services = desktop_services.DesktopServices(window, STANDARD_PROFILE, auto_connect=True)
    services._retry_auto_connect()
    qapp.processEvents()
    assert warnings == [] and attempts == []
    assert "adb.exe not found" in window.statusBar().currentMessage()
    assert services._auto_timer.isActive()
    services.disconnect()


def test_live_ui_waits_for_ldplayer_and_retries_without_popup(window, monkeypatch, tmp_path):
    from PySide6.QtCore import QDeadlineTimer
    from PySide6.QtTest import QTest
    from src.battle_helper import live_session
    from src.battle_helper.runtime import STANDARD_PROFILE
    from src.battle_helper.ui import desktop_services

    team = tmp_path / "team.txt"
    team.write_text("team", encoding="utf-8")
    monkeypatch.setattr(desktop_services, "own_team_file", lambda _format_id: team)
    # Hermetic: LDPlayer need not be installed on the test machine.
    monkeypatch.setattr(desktop_services, "find_ldplayer_adb", lambda _configured=None: tmp_path / "adb.exe")
    warnings = []
    monkeypatch.setattr(desktop_services.QMessageBox, "warning", lambda *args: warnings.append(args))
    attempts = []

    def connect(**_kwargs):
        attempts.append(True)
        if len(attempts) == 1:
            raise RuntimeError("No usable ADB device")
        if len(attempts) == 2:
            raise RuntimeError("Frida observer unavailable")
        return tmp_path / "session"

    monkeypatch.setattr(live_session, "ensure_live_journal", connect)
    opened = []
    monkeypatch.setattr(window.controller, "open_direct_follow", opened.append)
    services = desktop_services.DesktopServices(window, STANDARD_PROFILE, auto_connect=True)
    assert services._auto_timer.interval() == 5_000
    window.show()

    def wait_for_attempt(expected):
        # The worker records the attempt before Qt delivers its completion to the UI.
        deadline = QDeadlineTimer(2_000)
        while len(attempts) < expected or "Connecting" in services.busy:
            assert not deadline.hasExpired(), f"Connection attempt {expected} did not complete"
            QTest.qWait(10)
        assert len(attempts) == expected

    wait_for_attempt(1)
    assert "Waiting for LDPlayer" in window.statusBar().currentMessage()
    assert warnings == []
    assert window.isVisible()
    services._retry_auto_connect()
    wait_for_attempt(2)
    assert warnings == []
    assert services._auto_timer.isActive()
    services._retry_auto_connect()
    wait_for_attempt(3)
    assert opened == [tmp_path / "session"]
    assert not services._auto_timer.isActive()
    services.close()


def test_owned_reader_disconnect_retries_quietly(window, monkeypatch, tmp_path):
    from src.battle_helper.runtime import STANDARD_PROFILE
    from src.battle_helper.ui import desktop_services

    old = tmp_path / "old-reader"
    old.mkdir()
    warnings = []
    monkeypatch.setattr(desktop_services.QMessageBox, "warning", lambda *args: warnings.append(args))
    cleared = []
    monkeypatch.setattr(window.controller, "_install_source", lambda *_args: cleared.append(True))
    services = desktop_services.DesktopServices(window, STANDARD_PROFILE, owned_session=old)
    services._auto_connect = True
    services._complete("Reconnecting", None, "No usable ADB device")
    assert warnings == []
    assert (old / "stop.request").is_file()
    assert cleared == [True]
    assert services._auto_timer.isActive()
    assert services._auto_timer.interval() == 5_000
    services.close()


def test_deleted_reference_anchor_does_not_freeze_refresh(window, qapp):
    from PySide6.QtWidgets import QLabel

    presentation = _analysis_with_damage()
    window.apply_presentation(presentation)
    qapp.processEvents()
    host = window._reference_host
    assert host is not None
    ghost = QLabel("ghost", window)
    ghost.show()
    qapp.processEvents()
    host.pin("them:1", ghost)
    qapp.processEvents()
    assert host.is_open()
    ghost.setParent(None)
    ghost.deleteLater()
    qapp.processEvents()
    window.apply_presentation(presentation)
    qapp.processEvents()
    assert "Milotic" in window._our_a.title.text()
    assert "Selected set" in window._grid_caption.text()


def test_damage_and_threat_tabs_are_not_nested_scroll_areas(window, qapp):
    presentation = _analysis_with_damage()
    window.apply_presentation(presentation)
    qapp.processEvents()
    nested = window._tabs_widget.findChildren(QScrollArea)
    assert nested == []
    assert window._scroll is not None
    assert window._tabs_widget.sizePolicy().verticalPolicy() == QSizePolicy.Minimum
    assert window._speed_line.minimumHeight() == window._speed_line.maximumHeight()
    assert window._tabs_widget.minimumHeight() == window._tabs_widget.maximumHeight()
    assert window._tabs_widget.minimumHeight() > 200
    texts = [label.text() for label in window._tabs_widget.findChildren(QLabel)]
    assert any("Protect" in text for text in texts)
    assert any("Status" in text or "%" in text for text in texts)
    assert window.width() <= 560
    assert window._scroll.horizontalScrollBarPolicy() == Qt.ScrollBarAlwaysOff
    assert window._scroll.horizontalScrollBar().maximum() == 0


def test_companion_does_not_widen_on_live_refresh(window, qapp):
    presentation = _analysis_with_damage()
    window.resize(480, 860)
    window.show()
    window.apply_presentation(presentation)
    qapp.processEvents()
    assert window.width() <= 560
    window.apply_presentation(presentation)
    qapp.processEvents()
    assert window.width() <= 560
    assert window.maximumWidth() == 560


def test_same_board_live_tick_does_not_rebuild_tabs(window, qapp):
    presentation = _analysis_with_damage()
    window.apply_presentation(presentation)
    qapp.processEvents()
    page = window._tabs_widget.widget(0)
    buttons = page.findChildren(QPushButton) if page is not None else []
    first = buttons[0] if buttons else None
    window.apply_presentation(replace(presentation, sequence=presentation.sequence + 1, source_label="live tick"))
    qapp.processEvents()
    assert window._tabs_widget.widget(0) is page
    if first is not None:
        rebuilt = window._tabs_widget.widget(0).findChildren(QPushButton)
        assert rebuilt and rebuilt[0] is first
    assert window._source.text() == "live tick"


def test_same_visible_board_calculation_status_does_not_rebuild_tabs(window, qapp):
    presentation = _analysis_with_damage()
    window.apply_presentation(presentation)
    qapp.processEvents()
    page = window._tabs_widget.widget(0)
    buttons = page.findChildren(QPushButton) if page is not None else []
    first = buttons[0] if buttons else None
    updating = replace(
        presentation,
        analysis=replace(presentation.analysis),
        previous_board_updating=True,
    )
    window.apply_presentation(updating)
    qapp.processEvents()
    assert window._badge.text() == "Updating"
    assert window._tabs_widget.widget(0) is page
    if first is not None:
        assert window._tabs_widget.widget(0).findChildren(QPushButton)[0] is first
    window.apply_presentation(replace(updating, previous_board_updating=False))
    qapp.processEvents()
    assert window._tabs_widget.widget(0) is page


def test_full_board_refresh_paints_only_after_widgets_are_replaced(window, monkeypatch):
    presentation = _analysis_with_damage()
    window.apply_presentation(presentation)
    original = window._apply_presentation_body
    paint_states = []

    def apply(value):
        paint_states.append(window._scroll.viewport().updatesEnabled())
        original(value)

    monkeypatch.setattr(window, "_apply_presentation_body", apply)
    window.apply_presentation(replace(presentation, damage_empty_label="Updated"))
    assert paint_states == [False]
    assert window._scroll.viewport().updatesEnabled()


def test_match_stage_preview_shows_in_header(window, qapp):
    snapshot = replace(_snow_snapshot(), match_stage="preview", phase=Phase.TEAM_PREVIEW, sequence=1)
    presentation = build_presentation(snapshot=snapshot, source_kind="live", source_name="direct_reader")
    window.apply_presentation(presentation)
    qapp.processEvents()
    assert window._stage.text() == "Preview"
    battle = replace(presentation, match_stage="battle", match_stage_label="In battle")
    window.apply_presentation(battle)
    qapp.processEvents()
    assert window._stage.text() == "In battle"


def test_tab_wheel_scrolls_companion_column(window, qapp):
    from PySide6.QtCore import QPoint, QPointF
    from PySide6.QtGui import QWheelEvent

    presentation = _analysis_with_damage()
    window.resize(420, 240)
    window.show()
    window.apply_presentation(presentation)
    qapp.processEvents()
    bar = window._scroll.verticalScrollBar()
    if bar.maximum() <= 0:
        window.resize(420, 200)
        qapp.processEvents()
    if bar.maximum() <= 0:
        pytest.skip("companion content was not tall enough to scroll")
    before = bar.value()
    pos = QPointF(window._tabs_widget.tabBar().rect().center())
    global_pos = QPointF(window._tabs_widget.tabBar().mapToGlobal(window._tabs_widget.tabBar().rect().center()))
    event = QWheelEvent(
        pos,
        global_pos,
        QPoint(0, 0),
        QPoint(0, -240),
        Qt.NoButton,
        Qt.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(window._tabs_widget.tabBar(), event)
    qapp.processEvents()
    assert bar.value() > before
    assert window._tabs_widget.currentIndex() == 0


def test_mega_scenario_selector_changes_controller_choice(window, qapp):
    presentation = synthetic_assumed_mega()
    opponent = presentation.chips_them[0]
    options = (
        MegaChoice("base", "Current form", "Charizard"),
        MegaChoice("charizardmegax", "Mega Charizard X", "Charizard-Mega-X", "Charizardite X"),
        MegaChoice("charizardmegay", "Mega Charizard Y", "Charizard-Mega-Y", "Charizardite Y"),
    )
    window.apply_presentation(replace(
        presentation,
        mega_options={opponent.entity_id: options},
        mega_selected={opponent.entity_id: "base"},
    ))
    selector = window.findChild(QComboBox)
    assert selector is not None
    assert selector.count() == 3
    selector.setCurrentIndex(2)
    qapp.processEvents()
    assert window.controller.mega_choices[opponent.entity_id] == "charizardmegay"


def test_mega_selector_survives_unrelated_hp_refresh(window, qapp):
    presentation = synthetic_assumed_mega()
    opponent = presentation.chips_them[0]
    options = (
        MegaChoice("base", "Current form", "Charizard"),
        MegaChoice("charizardmegax", "Mega Charizard X", "Charizard-Mega-X", "Charizardite X"),
    )
    mega = replace(
        presentation,
        mega_options={opponent.entity_id: options},
        mega_selected={opponent.entity_id: "base"},
    )
    window.apply_presentation(mega)
    selector = window.findChild(QComboBox)
    assert selector is not None
    window.apply_presentation(replace(
        mega,
        chips_them=(replace(opponent, hp_text="80%"), *mega.chips_them[1:]),
    ))
    qapp.processEvents()
    assert window.findChild(QComboBox) is selector


def test_hp_label_only_refresh_keeps_unrelated_tabs_without_layout_pass(window, monkeypatch):
    frame = _analysis_with_damage()
    window.apply_presentation(frame)
    calls = {name: 0 for name in ("_discard", "_render_damage", "_render_threats", "_render_sets", "_fit_tabs")}
    for name in calls:
        original = getattr(window, name)

        def counted(*args, _name=name, _original=original, **kwargs):
            calls[_name] += 1
            return _original(*args, **kwargs)

        monkeypatch.setattr(window, name, counted)
    window.apply_presentation(replace(
        frame, chips_them=(replace(frame.chips_them[0], hp_text="80% displayed"), *frame.chips_them[1:]),
    ))
    assert calls == {"_discard": 0, "_render_damage": 0, "_render_threats": 0, "_render_sets": 0, "_fit_tabs": 0}


def test_chrome_health_reaches_companion_and_open_overlay(window):
    frame = _analysis_with_damage()
    window.overlay = CompactOverlay()
    window.apply_presentation(frame)
    for state, badge in (("frozen", "Frozen"), ("calculating", "Updating"),
                         ("stale", "Stale"), ("integrity_lost", "Integrity lost"),
                         ("ready", "Recorded")):
        changed = replace(frame, display_state=state, frozen=state == "frozen")
        window.apply_presentation(changed)
        assert window._badge.text() == badge
        assert window.overlay._badge.text().startswith(badge)
        if state in {"stale", "integrity_lost"}:
            assert window.overlay._target_a.text() == ""


def test_status_accuracy_has_wrapped_secondary_line(window):
    cell = DamageCellView(
        view_id="status", attacker_id="us:0", target_id="them:0", move_id="hypnosis",
        move_label="Hypnosis", move_type="Psychic", attacker_label="Milotic",
        target_label="Milotic", target_scope="single", status_move=True,
        primary_text="Status · 60% accuracy",
    )
    button = window._damage_button(cell, "")
    labels = button.findChildren(QLabel)
    assert labels[0].text() == "Status"
    assert labels[1].text() == "60% accuracy"
    assert labels[1].wordWrap()
    button.deleteLater()


def test_confirmed_singles_hides_second_slot_but_sparse_doubles_keeps_it(window, qapp):
    base = _snow_snapshot()
    actives = {key: value for key, value in base.actives.items() if key[1] == "A"}
    singles = build_presentation(snapshot=replace(base, format_id=REGULATION.singles_format, actives=actives))
    window.show()
    window.apply_presentation(singles)
    qapp.processEvents()
    assert not window._our_b.isVisible()
    assert not window._opp_b.isVisible()
    doubles = build_presentation(snapshot=replace(base, actives=actives))
    window.apply_presentation(doubles)
    qapp.processEvents()
    assert window._our_b.isVisible()
    assert window._opp_b.isVisible()


def test_updating_frame_keeps_calculation_scope_only_for_same_matchup(window, monkeypatch):
    from src.battle_helper.observation_adapter import SourceHealth

    controller = window.controller
    previous = _analysis_with_damage()
    controller._presentation = previous
    controller._last_identity = previous.board_identity
    health = SourceHealth(source="reviewed_recording", connected=True)

    class Source:
        index = 0

        def __init__(self, snapshot):
            self.snapshot = snapshot

        def latest(self):
            return SimpleNamespace(snapshot=self.snapshot, issues=(), own_sets={})

        def health(self):
            return health

        def __len__(self):
            return 1

    snapshot = _snow_snapshot()
    changed_mon = replace(snapshot.mons["them:0"], hp=observed(
        hp_observed_percent(80), entity_id="them:0", field_name="hp",
    ))
    controller.source = Source(replace(snapshot, mons={**snapshot.mons, "them:0": changed_mon}, sequence=74))
    controller.source_kind = "recorded"
    controller.source_name = "reviewed_recording"
    monkeypatch.setattr(controller, "_dispatch", lambda request: None)
    controller._request_current(clear_candidate=False)
    updating = controller.presentation
    assert updating.display_state == "calculating"
    assert updating.previous_board_updating
    assert updating.damage_by_attacker == previous.damage_by_attacker
    assert updating.sets == previous.sets
    assert updating.chips_them[0].hp_text == "80% displayed"
    assert not controller._compatible_calculation_frame(
        previous, replace(updating, chips_them=(
            replace(updating.chips_them[0], form_label="Milotic (alternate)"),
            *updating.chips_them[1:],
        )),
    )

    switched = replace(snapshot, actives={**snapshot.actives, ("them", "A"): "them:2"},
                       mons={**snapshot.mons, "them:2": _mon("them:2", "them", "A", "Garchomp")}, sequence=75)
    controller.source.snapshot = switched
    controller._request_current(clear_candidate=False)
    assert controller.presentation.damage_by_attacker != previous.damage_by_attacker
    assert not controller.presentation.previous_board_updating


def test_recalculated_damage_updates_existing_cell_widget(window):
    frame = _analysis_with_damage()
    window.controller.select_attacker("us:1")
    window.apply_presentation(frame)
    cell = frame.damage_by_attacker["us:1"][0].cells[0]
    button = window._damage_buttons[cell.view_id]
    changed_cell = replace(cell, primary_text="33.3–40.0%")
    old_row = frame.damage_by_attacker["us:1"][0]
    changed_row = replace(old_row, cells=(changed_cell, *old_row.cells[1:]))
    window.apply_presentation(replace(frame, damage_by_attacker={
        **frame.damage_by_attacker, "us:1": (changed_row,),
    }))
    assert window._damage_buttons[cell.view_id] is button
    assert button._primary_label.text() == "33.3–40.0%"


def test_hidden_sets_tab_renders_latest_frame_when_opened(window, qapp):
    frame = _analysis_with_damage()
    window.apply_presentation(frame)
    changed = replace(frame, sets=replace(frame.sets, mode_blurb="Latest candidate scope"))
    window.apply_presentation(changed)
    assert 2 in window._dirty_tabs
    window._tabs_widget.setCurrentIndex(2)
    qapp.processEvents()
    assert window._sets_blurb.text() == "Latest candidate scope"
    assert 2 not in window._dirty_tabs


def test_field_timer_update_reuses_condition_label(window):
    frame = _analysis_with_damage()
    window.apply_presentation(frame)
    key = next(iter(window._condition_widgets))
    label = window._condition_widgets[key]
    changed = replace(frame, conditions=(replace(frame.conditions[0], timer="4 turns", label="Field · Snow · 4 turns"),))
    window.apply_presentation(changed)
    assert window._condition_widgets[key] is label
    assert "4 turns" in label.text()


def test_recalculated_threat_updates_existing_row_widget(window):
    frame = _analysis_with_damage()
    defender = frame.chips_us[0].entity_id
    threat = ThreatRowView(
        view_id="incoming:one", kind="revealed", attacker_id="them:0", target_id=defender,
        move_id="surf", title="Surf", subtitle="Milotic", damage_text="30–35%",
        source_kind_label="Observed",
    )
    group = replace(frame.threats_by_defender[defender], revealed=(threat,))
    frame = replace(frame, threats_by_defender={**frame.threats_by_defender, defender: group})
    window._tabs_widget.setCurrentIndex(1)
    window.apply_presentation(frame)
    host = window._threat_row_widgets[threat.view_id][0]
    changed = replace(group, revealed=(replace(threat, damage_text="40–45%"),),
                      survival_text="Updated survival after HP change")
    window.apply_presentation(replace(frame, threats_by_defender={**frame.threats_by_defender, defender: changed}))
    assert window._threat_row_widgets[threat.view_id][0] is host
    assert window._threat_row_widgets[threat.view_id][2].text() == "40–45%"
    assert "Updated survival" in window._survival.text()


def test_sets_selection_updates_existing_candidate_widget(window):
    frame = _analysis_with_damage()
    bundle = BundleView(bundle_id="candidate", label="Candidate A", mode="meta_fallback", selected=True)
    frame = replace(frame, sets=replace(frame.sets, bundles=(bundle,)))
    window._tabs_widget.setCurrentIndex(2)
    window.apply_presentation(frame)
    title, _, _, _, button = window._sets_bundle_widgets[bundle.bundle_id]
    changed = replace(bundle, label="Candidate A updated", selected=False)
    window.apply_presentation(replace(frame, sets=replace(frame.sets, bundles=(changed,))))
    assert window._sets_bundle_widgets[bundle.bundle_id][0] is title
    assert window._sets_bundle_widgets[bundle.bundle_id][4] is button
    assert title.text() == "Candidate A updated"
    assert button.isEnabled()


def test_hypothetical_mega_speed_mark_has_badge_and_observed_opponent_does_not(window, qapp):
    frame = _analysis_with_damage()
    opponent = next(value for value in frame.speed_values if value.side == "them")
    hypothetical = replace(opponent, entity_id="them:potential:mega", potential_mega=True,
                           form_label="Milotic (what-if)")
    window.show()
    window.apply_presentation(replace(frame, speed_values=(*frame.speed_values, hypothetical)))
    qapp.processEvents()
    observed_button = window._speed_line.markers()[opponent.entity_id]
    what_if_button = window._speed_line.markers()[hypothetical.entity_id]
    assert not observed_button.what_if_badge.isVisible()
    assert what_if_button.what_if_badge.isVisible()
    assert "border: 2px solid" in observed_button.styleSheet()
