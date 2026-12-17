"""Companion panel: board context, speed line, Damage / Threats / Sets."""

from __future__ import annotations

from time import perf_counter_ns

from PySide6.QtCore import QEvent, QObject, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QGuiApplication, QKeySequence, QShortcut, QWheelEvent
from PySide6.QtWidgets import (
    QAbstractScrollArea,
    QApplication,
    QButtonGroup,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from config.regulation import REGULATION

_COMPANION_MIN_WIDTH = 420
_COMPANION_MIN_HEIGHT = 620
_COMPANION_DEFAULT_WIDTH = 480
_COMPANION_DEFAULT_HEIGHT = 860
_COMPANION_MAX_WIDTH = 560

from .controller import HelperController
from .delegates import RangeMark
from .overlay import CompactOverlay
from .pokemon_reference import PokemonReferenceHost, SpeedLineWidget
from .presentation import (
    BoardChip,
    DamageRowView,
    HelperPresentation,
    chrome_badge,
    detail_for_cell,
    detail_for_speed,
)
from . import refresh_trace
from .localization import tr
from .theme import CAUTION, LINE
from .window_anchor import WindowAnchor, restore_geometry, save_geometry


class _ScrollPin(QObject):
    """Keep the companion viewport still while live packets rebuild widgets."""

    def __init__(self, scroll: QScrollArea) -> None:
        super().__init__(scroll)
        self._bar = scroll.verticalScrollBar()
        self._value = 0
        self._armed = False
        self._bar.rangeChanged.connect(self._on_range)
        self._settle = QTimer(self)
        self._settle.setSingleShot(True)
        self._settle.timeout.connect(self._disarm)

    def begin(self) -> None:
        self._settle.stop()
        self._value = self._bar.value()
        self._armed = True

    def end(self) -> None:
        self._restore()
        self._settle.start(0)

    def shutdown(self) -> None:
        self._armed = False
        self._settle.stop()
        try:
            self._bar.rangeChanged.disconnect(self._on_range)
        except (RuntimeError, TypeError):
            pass

    def _restore(self) -> None:
        if not self._armed:
            return
        self._bar.setValue(min(self._value, self._bar.maximum()))

    def _disarm(self) -> None:
        self._restore()
        self._armed = False

    def _on_range(self, _minimum: int, maximum: int) -> None:
        if self._armed:
            self._bar.setValue(min(self._value, maximum))


def _layout_height(layout) -> int:
    """Unconstrained height of a box layout, including nested rows."""

    if layout is None:
        return 0
    layout.activate()
    margins = layout.contentsMargins()
    spacing = max(layout.spacing(), 0)
    vertical = isinstance(layout, QVBoxLayout)
    sizes: list[int] = []
    for index in range(layout.count()):
        item = layout.itemAt(index)
        if item is None:
            continue
        widget = item.widget()
        child = item.layout()
        if widget is not None:
            widget.ensurePolished()
            height = max(
                widget.minimumHeight(),
                widget.minimumSizeHint().height(),
                widget.sizeHint().height(),
            )
        elif child is not None:
            height = _layout_height(child)
        else:
            height = item.sizeHint().height()
        if height > 0:
            sizes.append(height)
    if not sizes:
        content = 0
    elif vertical:
        content = sum(sizes) + spacing * (len(sizes) - 1)
    else:
        content = max(sizes)
    return content + margins.top() + margins.bottom()


def _page_content_height(page: QWidget | None) -> int:
    if page is None:
        return 0
    page.ensurePolished()
    layout_h = _layout_height(page.layout())
    return max(layout_h, page.minimumSizeHint().height(), page.sizeHint().height())


class _CompanionTabWidget(QTabWidget):
    """Tab pages size to their rows. Wheel events scroll the companion column."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._wheel_target: QScrollArea | None = None
        self.setDocumentMode(True)
        self.setUsesScrollButtons(False)
        self.setElideMode(Qt.ElideNone)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)
        bar = self.tabBar()
        bar.setUsesScrollButtons(False)
        bar.setExpanding(False)
        bar.installEventFilter(self)
        self.installEventFilter(self)

    def set_wheel_target(self, scroll: QScrollArea) -> None:
        self._wheel_target = scroll

    def addTab(self, widget, *args):  # noqa: N802 - Qt API
        widget.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)
        widget.installEventFilter(self)
        return super().addTab(widget, *args)

    def eventFilter(self, watched, event) -> bool:  # noqa: N802 - Qt API
        if event.type() == QEvent.Type.Wheel:
            return self._forward_wheel(event)
        return super().eventFilter(watched, event)

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802 - Qt API
        if not self._forward_wheel(event):
            event.ignore()

    def _forward_wheel(self, event: QWheelEvent) -> bool:
        target = self._wheel_target
        if target is None:
            event.ignore()
            return False
        QApplication.sendEvent(target.viewport(), event)
        return True

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return QSize(_COMPANION_DEFAULT_WIDTH - 32, max(super().sizeHint().height(), self._fitted_height()))

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return QSize(0, max(super().minimumSizeHint().height(), self._fitted_height()))

    def _fitted_height(self) -> int:
        page = self.currentWidget()
        bar = self.tabBar()
        bar_h = bar.sizeHint().height() if bar is not None else 28
        return max(_page_content_height(page) + bar_h + 16, 160)


class _CompanionScrollArea(QScrollArea):
    """Viewport follows the window; content wrap cannot auto-widen the HUD."""

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return QSize(_COMPANION_DEFAULT_WIDTH, _COMPANION_DEFAULT_HEIGHT)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return QSize(_COMPANION_MIN_WIDTH, _COMPANION_MIN_HEIGHT)


class ChipWidget(QFrame):
    def __init__(self, side: str, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("chipOwn" if side == "us" else "chipOpp")
        self.setFrameShape(QFrame.NoFrame)
        self.setFocusPolicy(Qt.TabFocus)
        self.setAttribute(Qt.WA_Hover, True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 4, 8, 4)
        layout.setSpacing(2)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)
        self.title = QLabel()
        self.title.setObjectName("chipTitle")
        self.title.setWordWrap(True)
        self.meta = QLabel()
        self.meta.setObjectName("metaLabel")
        self.meta.setWordWrap(True)
        layout.addWidget(self.title)
        layout.addWidget(self.meta)

    def set_chip(self, chip: BoardChip | None, *, vacant_title: str = "Empty", vacant_meta: str = "No Pokémon") -> None:
        if chip is None:
            self.title.setText(vacant_title)
            self.meta.setText(vacant_meta)
            self.setAccessibleName(vacant_title)
            return
        self.title.setText(f"{chip.slot_title} · {chip.form_label}")
        bits = [chip.hp_text]
        if chip.assumed_mega_label:
            bits.append(chip.assumed_mega_label)
        if chip.status:
            bits.append(chip.status)
        self.meta.setText(" · ".join(bits))
        self.setAccessibleName(chip.accessible_name)


class CompanionWindow(QMainWindow):
    inspectionChanged = Signal(str)

    def __init__(self, controller: HelperController | None = None, parent=None) -> None:
        super().__init__(parent)
        self.controller = controller or HelperController(self)
        self.anchor = WindowAnchor()
        self.overlay: CompactOverlay | None = None
        self._attacker_group = QButtonGroup(self)
        self._attacker_group.setExclusive(True)
        self._defender_group = QButtonGroup(self)
        self._defender_group.setExclusive(True)
        self._speed_line: SpeedLineWidget | None = None
        self._reference_host: PokemonReferenceHost | None = None
        self._scroll: QScrollArea | None = None
        self._scroll_pin: _ScrollPin | None = None
        self._presentation = None
        self._expanded_battle_key: tuple[str, str, int, str] | None = None
        self._expanded_source_generation: int | None = None
        self._expanded_tab_height = 0
        self._expanded_tab_heights: dict[int, int] = {}
        self._dirty_tabs: set[int] = set()
        self.setWindowTitle("Battle helper")
        self.setMinimumSize(_COMPANION_MIN_WIDTH, _COMPANION_MIN_HEIGHT)
        self.setMaximumWidth(_COMPANION_MAX_WIDTH)
        self.resize(_COMPANION_DEFAULT_WIDTH, _COMPANION_DEFAULT_HEIGHT)
        self._build()
        if self._scroll is not None:
            self._scroll_pin = _ScrollPin(self._scroll)
        self._reference_host = PokemonReferenceHost(self)
        if self._speed_line is not None:
            self._speed_line.set_reference_host(self._reference_host)
        if self._scroll is not None:
            self._scroll.verticalScrollBar().valueChanged.connect(self._on_companion_scroll)
        self._bind_controller()
        restore_geometry(self, "companion")
        if self.width() > _COMPANION_MAX_WIDTH:
            self.resize(_COMPANION_MAX_WIDTH, self.height())
        self.apply_presentation(self.controller.presentation)

    def closeEvent(self, event) -> None:
        services = getattr(self, "desktop_services", None)
        if services is not None:
            services.close()
        if self._scroll_pin is not None:
            self._scroll_pin.shutdown()
        save_geometry(self, "companion")
        if self._reference_host is not None:
            self._reference_host.shutdown()
        if self.overlay is not None:
            save_geometry(self.overlay, "compact")
            self.overlay.close()
        self.controller.close()
        super().closeEvent(event)

    def apply_presentation(self, presentation: HelperPresentation) -> None:
        self._apply_presentation(presentation)
        from .localization import translate_tree
        translate_tree(self)
        if self.overlay is not None:
            translate_tree(self.overlay)

    def _apply_presentation(self, presentation: HelperPresentation) -> None:
        tracing = refresh_trace.enabled()
        if tracing:
            started = perf_counter_ns()
            before_widgets = {id(widget) for widget in self.findChildren(QWidget)}
            self._trace_discarded = 0
            self._trace_layout_passes = 0
            previous = self._presentation
        self._track_battle_layout(presentation)
        if self._board_widgets_unchanged(presentation):
            self._apply_chrome(presentation)
            if tracing:
                self._trace_refresh(previous, presentation, started, before_widgets)
            return
        paint_hosts = [self._scroll.viewport()] if self._scroll is not None else []
        if self.overlay is not None:
            paint_hosts.append(self.overlay)
        previous_updates = [(host, host.updatesEnabled()) for host in paint_hosts]
        for host in paint_hosts:
            host.setUpdatesEnabled(False)
        try:
            if self._scroll_pin is not None:
                self._scroll_pin.begin()
            if self._reference_host is not None:
                self._reference_host.begin_rebuild()
            self._apply_presentation_body(presentation)
        finally:
            if self._reference_host is not None:
                self._reference_host.end_rebuild()
            if self._scroll_pin is not None:
                self._scroll_pin.end()
            for host, enabled in previous_updates:
                host.setUpdatesEnabled(enabled)
        if tracing:
            self._trace_refresh(previous, presentation, started, before_widgets)

    def _trace_refresh(self, previous, presentation, started: int, before_widgets: set[int]) -> None:
        after_widgets = {id(widget) for widget in self.findChildren(QWidget)}
        changed = []
        for name, old, new in (
            ("board", (previous.chips_us, previous.chips_them, previous.format_id) if previous else None,
             (presentation.chips_us, presentation.chips_them, presentation.format_id)),
            ("conditions", previous.conditions if previous else None, presentation.conditions),
            ("speed", previous.speed_values if previous else None, presentation.speed_values),
            ("mega", previous.mega_selected if previous else None, presentation.mega_selected),
            ("damage", previous.damage_by_attacker if previous else None, presentation.damage_by_attacker),
            ("threats", previous.threats_by_defender if previous else None, presentation.threats_by_defender),
            ("sets", previous.sets if previous else None, presentation.sets),
        ):
            if old != new:
                changed.append(name)
        refresh_trace.trace(
            "ui_apply", source_generation=presentation.source_generation,
            battle_id=presentation.battle_id, epoch=presentation.lifecycle_epoch,
            revision=presentation.request_revision, display_state=presentation.display_state,
            changed=changed, created=len(after_widgets - before_widgets),
            discarded=self._trace_discarded, layout_passes=self._trace_layout_passes,
            duration_ms=round((perf_counter_ns() - started) / 1_000_000, 3),
        )

    def _board_widgets_unchanged(self, presentation: HelperPresentation) -> bool:
        prev = self._presentation
        if prev is None:
            return False
        return (
            prev.receipt is presentation.receipt
            and (prev.receipt is not None or prev.analysis is presentation.analysis)
            and prev.source_generation == presentation.source_generation
            and prev.board_identity == presentation.board_identity
            and prev.format_id == presentation.format_id
            and prev.chips_us == presentation.chips_us
            and prev.chips_them == presentation.chips_them
            and prev.conditions == presentation.conditions
            and prev.conditions_empty_label == presentation.conditions_empty_label
            and prev.speed_cells == presentation.speed_cells
            and prev.speed_values == presentation.speed_values
            and prev.speed_empty_label == presentation.speed_empty_label
            and prev.mega_options == presentation.mega_options
            and prev.mega_selected == presentation.mega_selected
            and prev.mega_scenario_label == presentation.mega_scenario_label
            and prev.switch_options == presentation.switch_options
            and prev.switch_selected == presentation.switch_selected
            and prev.switch_preview_label == presentation.switch_preview_label
            and prev.frozen == presentation.frozen
            and prev.trick_room == presentation.trick_room
            and prev.trick_room_text == presentation.trick_room_text
            and prev.priority_caption == presentation.priority_caption
            and prev.damage_by_attacker == presentation.damage_by_attacker
            and prev.damage_empty_label == presentation.damage_empty_label
            and prev.threats_by_defender == presentation.threats_by_defender
            and prev.sets == presentation.sets
            and prev.population_coverage_caption == presentation.population_coverage_caption
            and prev.pokemon_references == presentation.pokemon_references
            and prev.source_kind == presentation.source_kind
            and prev.replay_count == presentation.replay_count
            and prev.engine_error == presentation.engine_error
            and prev.advice_blocked == presentation.advice_blocked
            and prev.vacant_us_label == presentation.vacant_us_label
            and prev.vacant_us_meta == presentation.vacant_us_meta
            and prev.vacant_them_label == presentation.vacant_them_label
            and prev.vacant_them_meta == presentation.vacant_them_meta
        )

    def _apply_chrome(self, presentation: HelperPresentation) -> None:
        self._presentation = presentation
        self._badge.setText(chrome_badge(presentation))
        self._source.setText(presentation.source_label)
        self._format.setText(presentation.format_label)
        self._bind_stage(presentation)
        self._footer_left.setText(presentation.footer_left)
        self._footer_right.setText(f"Assumptions ({presentation.assumption_count})")
        self._sync_replay_controls(presentation)
        if presentation.engine_error:
            self._engine_banner.setText(presentation.engine_error)
            self._engine_banner.setVisible(True)
        else:
            self._engine_banner.setVisible(False)
        self._freeze_action.setChecked(presentation.frozen)
        if self._reference_host is not None:
            self._reference_host.set_presentation(presentation)
        if self.overlay is not None:
            self.overlay.apply_presentation(presentation, self.controller.inspected_cell_id)
        self._set_post_battle_visibility(presentation)

    def _set_post_battle_visibility(self, presentation: HelperPresentation) -> None:
        ended = presentation.match_stage == "ended"
        self._end_notice.setVisible(ended)
        for section in self._battle_sections:
            section.setVisible(not ended)
        self._end_spacer.setVisible(ended)
        self._footer_left.setVisible(not ended)
        self._footer_right.setVisible(not ended)
        if ended:
            self._inspector_frame.setVisible(False)

    def _apply_presentation_body(self, presentation: HelperPresentation) -> None:
        previous = self._presentation
        fit_active_tab = previous is None
        self._presentation = presentation
        self._badge.setText(chrome_badge(presentation))
        self._source.setText(presentation.source_label)
        self._format.setText(presentation.format_label)
        self._bind_stage(presentation)
        self._set_switch_controls(presentation)
        singles = presentation.format_id == REGULATION.singles_format
        board_changed = (
            previous is None or previous.format_id != presentation.format_id
            or previous.chips_us != presentation.chips_us
            or previous.chips_them != presentation.chips_them
            or previous.vacant_them_label != presentation.vacant_them_label
            or previous.vacant_them_meta != presentation.vacant_them_meta
            or previous.vacant_us_label != presentation.vacant_us_label
            or previous.vacant_us_meta != presentation.vacant_us_meta
        )
        if board_changed:
            self._bind_chips(self._opp_a, self._opp_b, presentation.chips_them, single_slot=singles, vacant_title=presentation.vacant_them_label, vacant_meta=presentation.vacant_them_meta)
            self._bind_chips(
                self._our_a,
                self._our_b,
                presentation.chips_us,
                single_slot=singles,
                vacant_title=presentation.vacant_us_label,
                vacant_meta=presentation.vacant_us_meta,
            )
        if previous is None or (previous.conditions, previous.conditions_empty_label) != (presentation.conditions, presentation.conditions_empty_label):
            self._set_conditions(presentation)
        if previous is None or (
            previous.speed_values, previous.trick_room, previous.advice_blocked,
            previous.speed_empty_label, previous.priority_caption,
        ) != (
            presentation.speed_values, presentation.trick_room, presentation.advice_blocked,
            presentation.speed_empty_label, presentation.priority_caption,
        ):
            self._set_speed(presentation)
        self._set_mega_controls(presentation)
        if self._reference_host is not None:
            try:
                self._reference_host.set_presentation(presentation)
            except RuntimeError:
                self._reference_host.dismiss()
            if board_changed:
                self._attach_chip(self._opp_a, presentation.chips_them[0] if presentation.chips_them else None)
                self._attach_chip(self._opp_b, presentation.chips_them[1] if len(presentation.chips_them) > 1 else None)
                self._attach_chip(self._our_a, presentation.chips_us[0] if presentation.chips_us else None)
                self._attach_chip(self._our_b, presentation.chips_us[1] if len(presentation.chips_us) > 1 else None)
        if previous is None or previous.chips_us != presentation.chips_us:
            self._set_attackers(presentation)
            self._set_defenders(presentation)
            if self._tabs_widget.currentIndex() in (0, 1):
                fit_active_tab = True
        attacker = self.controller.selected_attacker_id or presentation.default_attacker_id()
        target_headers = lambda frame: tuple((chip.entity_id, chip.form_label) for chip in frame.chips_them)
        if previous is None or (
            previous.damage_rows(attacker), target_headers(previous), previous.sets.bundles,
            previous.mega_scenario_label, previous.population_coverage_caption,
            previous.damage_empty_label, previous.advice_blocked,
        ) != (
            presentation.damage_rows(attacker), target_headers(presentation), presentation.sets.bundles,
            presentation.mega_scenario_label, presentation.population_coverage_caption,
            presentation.damage_empty_label, presentation.advice_blocked,
        ) or getattr(self, "_rendered_attacker_id", None) != attacker:
            if self._tabs_widget.currentIndex() == 0:
                self._render_damage(presentation, attacker)
                self._dirty_tabs.discard(0)
                fit_active_tab = True
            else:
                self._dirty_tabs.add(0)
        defender = self.controller.selected_defender_id or presentation.default_defender_id()
        if previous is None or (
            previous.threat_group(defender), previous.mega_scenario_label,
            previous.advice_blocked,
        ) != (
            presentation.threat_group(defender), presentation.mega_scenario_label,
            presentation.advice_blocked,
        ) or getattr(self, "_rendered_defender_id", None) != defender:
            if self._tabs_widget.currentIndex() == 1:
                self._render_threats(presentation, defender)
                self._dirty_tabs.discard(1)
                fit_active_tab = True
            else:
                self._dirty_tabs.add(1)
        if previous is None or previous.sets != presentation.sets:
            if self._tabs_widget.currentIndex() == 2:
                self._render_sets(presentation)
                self._dirty_tabs.discard(2)
                fit_active_tab = True
            else:
                self._dirty_tabs.add(2)
        self._render_details(presentation)
        self._footer_left.setText(presentation.footer_left)
        self._footer_right.setText(f"Assumptions ({presentation.assumption_count})")
        if fit_active_tab:
            self._fit_tabs()
        self._sync_replay_controls(presentation)
        if presentation.engine_error:
            self._engine_banner.setText(presentation.engine_error)
            self._engine_banner.setVisible(True)
        else:
            self._engine_banner.setVisible(False)
        if self.overlay is not None:
            self.overlay.apply_presentation(presentation, self.controller.inspected_cell_id)
        self._freeze_action.setChecked(presentation.frozen)
        self._set_post_battle_visibility(presentation)

    def _sync_replay_controls(self, presentation: HelperPresentation) -> None:
        self._replay_bar.setVisible(presentation.source_kind == "replay" and presentation.replay_count > 1)
        if presentation.replay_count:
            self._replay_slider.blockSignals(True)
            self._replay_slider.setMaximum(max(0, presentation.replay_count - 1))
            self._replay_slider.setValue(presentation.replay_index)
            self._replay_slider.blockSignals(False)
            self._replay_label.setText(f"{presentation.replay_index + 1}/{presentation.replay_count}")
        key = (presentation.source_generation, presentation.replay_count)
        if getattr(self, "_replay_marks_key", None) != key:
            self._replay_marks_key = key
            self._replay_jumps.blockSignals(True)
            self._replay_jumps.clear()
            self._replay_jumps.addItem("Jump to battle event…", -1)
            for mark in self.controller.replay_bookmarks:
                self._replay_jumps.addItem(f"{mark.index + 1}. {mark.label}", mark.index)
            self._replay_jumps.setEnabled(self._replay_jumps.count() > 1)
            self._replay_jumps.blockSignals(False)

    def _jump_to_replay_mark(self, position: int) -> None:
        step = self._replay_jumps.itemData(position)
        if isinstance(step, int) and step >= 0:
            self.controller.seek(step)
        self._replay_jumps.blockSignals(True)
        self._replay_jumps.setCurrentIndex(0)
        self._replay_jumps.blockSignals(False)

    # --- construction -------------------------------------------------------

    def _build(self) -> None:
        root = QWidget()
        self._content_root = root
        layout = QVBoxLayout(root)
        layout.setContentsMargins(16, 12, 16, 8)
        layout.setSpacing(8)
        layout.addLayout(self._header())
        self._engine_banner = QLabel()
        self._engine_banner.setObjectName("cautionLabel")
        self._engine_banner.setWordWrap(True)
        self._engine_banner.setVisible(False)
        layout.addWidget(self._engine_banner)
        self._end_notice = QLabel("Battle ended. Waiting for the next battle.")
        self._end_notice.setObjectName("sectionLabel")
        self._end_notice.setWordWrap(True)
        self._end_notice.setVisible(False)
        layout.addWidget(self._end_notice)
        self._battle_sections = (
            self._board(), self._conditions_host(), self._speed(), self._tabs(),
        )
        for section in self._battle_sections:
            layout.addWidget(section)
        layout.addWidget(self._inspector())
        layout.addWidget(self._replay())
        self._end_spacer = QWidget()
        self._end_spacer.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        self._end_spacer.setVisible(False)
        layout.addWidget(self._end_spacer)
        layout.addLayout(self._footer())
        root.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Minimum)
        scroll = _CompanionScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setSizeAdjustPolicy(QAbstractScrollArea.AdjustIgnored)
        scroll.setWidget(root)
        self._scroll = scroll
        self._tabs_widget.set_wheel_target(scroll)
        self.setCentralWidget(scroll)
        self._menus()
        QShortcut(QKeySequence("Ctrl+O"), self, activated=self._open_board)
        QShortcut(QKeySequence(Qt.Key_Space), self, activated=self.controller.toggle_freeze)
        QShortcut(QKeySequence(Qt.Key_Escape), self, activated=self._close_details)

    def _header(self) -> QHBoxLayout:
        row = QHBoxLayout()
        title = QLabel("Battle helper")
        title.setObjectName("titleLabel")
        self._badge = QLabel("No source")
        self._badge.setObjectName("metaLabel")
        self._source = QLabel("Open a board spec or replay")
        self._source.setObjectName("metaLabel")
        self._source.setWordWrap(True)
        self._format = QLabel()
        self._format.setObjectName("metaLabel")
        self._stage = QLabel("Waiting for battle")
        self._stage.setObjectName("metaLabel")
        left = QVBoxLayout()
        left.addWidget(title)
        left.addWidget(self._source)
        row.addLayout(left, 1)
        right = QVBoxLayout()
        right.addWidget(self._badge, alignment=Qt.AlignRight)
        right.addWidget(self._stage, alignment=Qt.AlignRight)
        right.addWidget(self._format, alignment=Qt.AlignRight)
        row.addLayout(right)
        return row

    def _board(self) -> QWidget:
        host = QWidget()
        grid = QGridLayout(host)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(8)
        opp = QLabel("Opponent")
        opp.setObjectName("oppLabel")
        ours = QLabel("Your side")
        ours.setObjectName("ownLabel")
        self._opp_a, self._opp_b = ChipWidget("them"), ChipWidget("them")
        self._our_a, self._our_b = ChipWidget("us"), ChipWidget("us")
        grid.addWidget(opp, 0, 0)
        grid.addWidget(self._opp_a, 0, 1)
        grid.addWidget(self._opp_b, 0, 2)
        grid.addWidget(ours, 1, 0)
        grid.addWidget(self._our_a, 1, 1)
        grid.addWidget(self._our_b, 1, 2)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(2, 1)
        return host

    def _conditions_host(self) -> QWidget:
        self._conditions_wrap = QWidget()
        self._conditions_wrap.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Minimum)
        self._conditions_layout = QHBoxLayout(self._conditions_wrap)
        self._conditions_layout.setContentsMargins(0, 0, 0, 0)
        self._conditions_layout.setSpacing(6)
        self._conditions_empty = QLabel("No conditions reported")
        self._conditions_empty.setObjectName("metaLabel")
        self._conditions_layout.addWidget(self._conditions_empty)
        self._conditions_layout.addStretch(1)
        return self._conditions_wrap

    def _speed(self) -> QWidget:
        host = QFrame()
        host.setObjectName("panel")
        layout = QVBoxLayout(host)
        self._switch_host = QVBoxLayout()
        layout.addLayout(self._switch_host)
        title_row = QHBoxLayout()
        title = QLabel("Effective Speed")
        title.setObjectName("sectionLabel")
        title_row.addWidget(title)
        title_row.addStretch(1)
        layout.addLayout(title_row)
        self._speed_line = SpeedLineWidget(compact=False, interactive=True)
        layout.addWidget(self._speed_line)
        self._speed_caption = QLabel()
        self._speed_caption.setObjectName("metaLabel")
        self._speed_caption.setWordWrap(True)
        layout.addWidget(self._speed_caption)
        self._mega_host = QVBoxLayout()
        layout.addLayout(self._mega_host)
        return host

    def _tabs(self) -> QTabWidget:
        self._tabs_widget = _CompanionTabWidget()
        self._tabs_widget.addTab(self._damage_tab(), "Damage")
        self._tabs_widget.addTab(self._threats_tab(), "Threats")
        self._tabs_widget.addTab(self._sets_tab(), "Sets")
        self._tabs_widget.currentChanged.connect(self._activate_tab)
        return self._tabs_widget

    def add_bug_report_tab(self, page: QWidget) -> None:
        self._tabs_widget.addTab(page, "Bug Report")
        self._fit_tabs()

    def _activate_tab(self, index: int) -> None:
        presentation = self._presentation
        if presentation is None:
            return
        if index in self._dirty_tabs:
            if index == 0:
                self._render_damage(presentation, self.controller.selected_attacker_id or presentation.default_attacker_id())
            elif index == 1:
                self._render_threats(presentation, self.controller.selected_defender_id or presentation.default_defender_id())
            elif index == 2:
                self._render_sets(presentation)
            self._dirty_tabs.discard(index)
        self._fit_tabs()

    def _damage_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(0, 8, 0, 0)
        self._attacker_row = QHBoxLayout()
        layout.addLayout(self._attacker_row)
        self._grid_caption = QLabel()
        self._grid_caption.setObjectName("metaLabel")
        self._grid_caption.setWordWrap(True)
        layout.addWidget(self._grid_caption)
        self._damage_host = QVBoxLayout()
        layout.addLayout(self._damage_host)
        self._coverage = QLabel()
        self._coverage.setObjectName("cautionLabel")
        self._coverage.setWordWrap(True)
        layout.addWidget(self._coverage)
        return tab

    def _threats_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(0, 8, 0, 0)
        self._defender_row = QHBoxLayout()
        layout.addLayout(self._defender_row)
        self._survival = QLabel()
        self._survival.setObjectName("metaLabel")
        self._survival.setWordWrap(True)
        layout.addWidget(self._survival)
        self._threats_host = QVBoxLayout()
        layout.addLayout(self._threats_host)
        return tab

    def _sets_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(0, 8, 0, 0)
        self._sets_mode = QLabel()
        self._sets_mode.setObjectName("sectionLabel")
        self._sets_mode.setWordWrap(True)
        self._sets_blurb = QLabel()
        self._sets_blurb.setObjectName("metaLabel")
        self._sets_blurb.setWordWrap(True)
        layout.addWidget(self._sets_mode)
        layout.addWidget(self._sets_blurb)
        self._sets_host = QVBoxLayout()
        layout.addLayout(self._sets_host)
        layout.addStretch(1)
        return tab

    def _inspector(self) -> QFrame:
        self._inspector_frame = QFrame()
        self._inspector_frame.setObjectName("inspector")
        self._inspector_frame.setVisible(False)
        layout = QVBoxLayout(self._inspector_frame)
        self._detail_title = QLabel()
        self._detail_title.setObjectName("sectionLabel")
        self._detail_title.setWordWrap(True)
        self._detail_primary = QLabel()
        self._detail_primary.setObjectName("primaryNumber")
        self._detail_primary.setWordWrap(True)
        self._detail_hit_mode = QComboBox()
        self._detail_hit_mode.addItem("Normal hit", "normal")
        self._detail_hit_mode.addItem("Critical hit", "critical")
        self._detail_hit_mode.setAccessibleName("Damage detail mode")
        self._detail_hit_mode.currentIndexChanged.connect(self._detail_mode_changed)
        self._detail_body = QLabel()
        self._detail_body.setObjectName("metaLabel")
        self._detail_body.setWordWrap(True)
        copy_btn = QPushButton("Copy calculation")
        copy_btn.clicked.connect(self._copy_detail)
        self._export_receipt_btn = QPushButton("Export calculation receipt…")
        self._export_receipt_btn.clicked.connect(self._export_receipt)
        layout.addWidget(self._detail_title)
        layout.addWidget(self._detail_hit_mode)
        layout.addWidget(self._detail_primary)
        layout.addWidget(self._detail_body)
        layout.addWidget(copy_btn, alignment=Qt.AlignLeft)
        layout.addWidget(self._export_receipt_btn, alignment=Qt.AlignLeft)
        return self._inspector_frame

    def _replay(self) -> QWidget:
        self._replay_bar = QWidget()
        outer = QVBoxLayout(self._replay_bar)
        outer.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        outer.addLayout(row)
        prev_btn = QPushButton("Previous")
        next_btn = QPushButton("Next")
        self._play_btn = QPushButton("Play")
        self._play_btn.setCheckable(True)
        prev_btn.clicked.connect(self.controller.step_back)
        next_btn.clicked.connect(self.controller.step_forward)
        self._play_btn.toggled.connect(self.controller.set_playing)
        self._replay_slider = QSlider(Qt.Horizontal)
        self._replay_slider.valueChanged.connect(self.controller.seek)
        self._replay_label = QLabel("1/1")
        self._replay_label.setObjectName("metaLabel")
        row.addWidget(prev_btn)
        row.addWidget(self._play_btn)
        row.addWidget(next_btn)
        row.addWidget(self._replay_slider, 1)
        row.addWidget(self._replay_label)
        self._replay_jumps = QComboBox()
        self._replay_jumps.setAccessibleName("Jump to replay battle event")
        self._replay_jumps.addItem("Jump to battle event…", -1)
        self._replay_jumps.setEnabled(False)
        self._replay_jumps.activated.connect(self._jump_to_replay_mark)
        outer.addWidget(self._replay_jumps)
        self._replay_bar.setVisible(False)
        return self._replay_bar

    def _footer(self) -> QHBoxLayout:
        row = QHBoxLayout()
        self._footer_left = QLabel()
        self._footer_left.setObjectName("footerLabel")
        self._footer_left.setWordWrap(True)
        self._footer_right = QToolButton()
        self._footer_right.setObjectName("footerLabel")
        self._footer_right.setText("Assumptions (0)")
        self._footer_right.clicked.connect(self._show_assumptions)
        row.addWidget(self._footer_left, 1)
        row.addWidget(self._footer_right)
        return row

    def _menus(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        file_menu.addAction("Open board…", self._open_board, QKeySequence("Ctrl+O"))
        file_menu.addAction("Open replay…", self._open_replay)
        file_menu.addAction("Open direct journal…", self._open_direct_journal)
        file_menu.addAction("Follow direct journal…", self._follow_direct_journal)
        file_menu.addAction("Load example", self.controller.load_example)
        file_menu.addSeparator()
        file_menu.addAction("Exit", self.close)
        view = self.menuBar().addMenu("&View")
        self._freeze_action = QAction("Frozen", self, checkable=True)
        self._freeze_action.triggered.connect(lambda: self.controller.toggle_freeze())
        view.addAction(self._freeze_action)
        view.addAction("Show compact overlay", self._show_overlay)
        view.addAction("Arrange compact overlay", self._layout_overlay)
        self._on_top = QAction("Always on top", self, checkable=True)
        self._on_top.triggered.connect(self._toggle_on_top)
        view.addAction(self._on_top)
        view.addAction("Attach to window…", self._pick_window)
        help_menu = self.menuBar().addMenu("&Help")
        help_menu.addAction("Diagnostics", self._diagnostics)
        help_menu.addAction("Retry engine", self.controller.retry_engine)
        self._record_receipts_action = QAction("Record local calculation receipts", self, checkable=True)
        self._record_receipts_action.setChecked(self.controller.receipt_recorder.status().enabled)
        self._record_receipts_action.toggled.connect(self.controller.receipt_recorder.set_enabled)
        view.addAction(self._record_receipts_action)
        self._receipt_status = QLabel()
        self._receipt_status.setWordWrap(True)
        self.statusBar().addPermanentWidget(self._receipt_status)
        self._receipt_timer = QTimer(self)
        self._receipt_timer.setInterval(1000)
        self._receipt_timer.timeout.connect(self._update_receipt_status)
        self._receipt_timer.start()
        self._update_receipt_status()

    def _bind_controller(self) -> None:
        self.controller.presentationChanged.connect(self.apply_presentation)
        self.controller.engineFailed.connect(lambda message: self._engine_banner.setText(message))

    # --- rendering ----------------------------------------------------------

    def _bind_stage(self, presentation: HelperPresentation) -> None:
        names = {
            "preview": "stagePreviewLabel",
            "battle": "stageBattleLabel",
            "ended": "cautionLabel",
        }
        self._stage.setText(presentation.match_stage_label)
        self._stage.setObjectName(names.get(presentation.match_stage, "metaLabel"))
        self._stage.style().unpolish(self._stage)
        self._stage.style().polish(self._stage)

    def _bind_chips(self, first: ChipWidget, second: ChipWidget, chips, *, single_slot: bool = False, vacant_title: str = "Empty", vacant_meta: str = "No Pokémon") -> None:
        first.set_chip(chips[0] if chips else None, vacant_title=vacant_title, vacant_meta=vacant_meta)
        second.set_chip(chips[1] if len(chips) > 1 else None, vacant_title=vacant_title, vacant_meta=vacant_meta)
        second.setVisible(not single_slot)

    def _attach_chip(self, widget: ChipWidget, chip: BoardChip | None) -> None:
        if self._reference_host is None or chip is None:
            return
        self._reference_host.attach(widget, chip.entity_id)

    def _set_conditions(self, presentation: HelperPresentation) -> None:
        keys = tuple((chip.scope, chip.effect) for chip in presentation.conditions)
        current = getattr(self, "_condition_widgets", {})
        if keys == getattr(self, "_condition_keys", None):
            self._conditions_empty.setText(presentation.conditions_empty_label)
            for key, chip in zip(keys, presentation.conditions):
                label = current[key]
                if label.text() != chip.label:
                    label.setText(chip.label)
                if label.accessibleName() != chip.accessible_name:
                    label.setAccessibleName(chip.accessible_name)
            return
        while self._conditions_layout.count():
            item = self._conditions_layout.takeAt(0)
        for key in set(current) - set(keys):
            self._discard(current[key])
        self._condition_keys = keys
        self._condition_widgets = {}
        if not presentation.conditions:
            self._conditions_empty.setText(presentation.conditions_empty_label)
            self._conditions_empty.setVisible(True)
            self._conditions_layout.addWidget(self._conditions_empty)
            self._conditions_layout.addStretch(1)
            return
        self._conditions_empty.setVisible(False)
        for key, chip in zip(keys, presentation.conditions):
            label = current.get(key)
            if label is None:
                label = QLabel()
                label.setObjectName("metaLabel")
                label.setWordWrap(True)
                label.setStyleSheet(f"padding:3px 7px;border:1px solid {LINE};border-radius:4px;")
            label.setText(chip.label)
            label.setAccessibleName(chip.accessible_name)
            self._conditions_layout.addWidget(label)
            self._condition_widgets[key] = label
        self._conditions_layout.addStretch(1)

    def _set_speed(self, presentation: HelperPresentation) -> None:
        if self._speed_line is not None:
            self._speed_line.set_presentation(presentation)
        note = presentation.priority_caption
        if any(value.assumed or not value.is_exact for value in presentation.speed_values):
            note += " · Ranges show possibilities; * marks assumptions"
        self._speed_caption.setText(note)
        self._speed_caption.setVisible(bool(note and presentation.speed_values))

    def _set_mega_controls(self, presentation: HelperPresentation) -> None:
        controls_key = tuple(
            (chip.entity_id, chip.title, presentation.mega_options[chip.entity_id],
             presentation.mega_selected.get(chip.entity_id, "base"))
            for chip in (*presentation.chips_us, *presentation.chips_them)
            if chip.entity_id in presentation.mega_options
        )
        if getattr(self, "_mega_controls_key", None) == controls_key:
            return
        self._mega_controls_key = controls_key
        self._clear_layout(self._mega_host)
        if not presentation.mega_options:
            return
        caption = QLabel("Mega scenario · Speed, Damage and Threats")
        caption.setObjectName("metaLabel")
        self._mega_host.addWidget(caption)
        for chip in (*presentation.chips_us, *presentation.chips_them):
            options = presentation.mega_options.get(chip.entity_id)
            if not options:
                continue
            row = QHBoxLayout()
            label = QLabel(chip.title)
            label.setObjectName("metaLabel")
            label.setWordWrap(True)
            row.addWidget(label, 1)
            selector = QComboBox()
            selector.setAccessibleName(f"Mega scenario for {chip.title}")
            for option in options:
                selector.addItem(option.label, option.choice_id)
            selected = presentation.mega_selected.get(chip.entity_id, "base")
            selector.setCurrentIndex(max(selector.findData(selected), 0))
            selector.currentIndexChanged.connect(
                lambda _index, entity=chip.entity_id, control=selector:
                self.controller.select_mega(entity, str(control.currentData()))
            )
            row.addWidget(selector, 1)
            self._mega_host.addLayout(row)
        active = any(choice != "base" for choice in presentation.mega_selected.values())
        if active:
            selected = QLabel(presentation.mega_scenario_label)
            selected.setObjectName("cautionLabel")
            selected.setWordWrap(True)
            self._mega_host.addWidget(selected)
            reset = QPushButton("Reset to observed forms")
            reset.clicked.connect(self.controller.reset_mega_scenarios)
            self._mega_host.addWidget(reset, alignment=Qt.AlignLeft)
        note = QLabel("Pale What-if Speed icons are hypothetical. Blue/pink outlines show sides; one Mega per side.")
        note.setObjectName("metaLabel")
        note.setWordWrap(True)
        self._mega_host.addWidget(note)

    def _set_switch_controls(self, presentation: HelperPresentation) -> None:
        key = (presentation.switch_options, presentation.switch_selected,
               presentation.switch_preview_label, presentation.frozen)
        if getattr(self, "_switch_controls_key", None) == key:
            return
        self._switch_controls_key = key
        self._clear_layout(self._switch_host)
        if not presentation.switch_options:
            return
        caption = QLabel(presentation.switch_preview_label or "Bench preview · choose a replacement")
        caption.setObjectName("cautionLabel")
        caption.setWordWrap(True)
        self._switch_host.addWidget(caption)
        for slot, options in presentation.switch_options.items():
            row = QHBoxLayout()
            row.addWidget(QLabel(f"Your {slot}"))
            selector = QComboBox()
            selector.setObjectName(f"benchPreview{slot}")
            selector.setAccessibleName(f"Bench preview for Your {slot}")
            selector.addItem("Observed field (no preview)", "")
            for option in options:
                selector.addItem(option.label, option.entity_id)
            selected = presentation.switch_selected.get(slot, "")
            selector.setCurrentIndex(max(selector.findData(selected), 0))
            selector.setEnabled(not presentation.frozen)
            selector.currentIndexChanged.connect(
                lambda _index, target=slot, control=selector:
                self.controller.select_switch(target, str(control.currentData()))
            )
            row.addWidget(selector, 1)
            self._switch_host.addLayout(row)
        note = QLabel("Preview Damage, Speed and Threats using the current field. "
                      "Entry abilities and hazards are not simulated. HP/status use available roster data.")
        if any(not option.brought_known for options in presentation.switch_options.values() for option in options):
            note.setText(note.text() + " Saved roster choices may include Pokémon not brought.")
        note.setObjectName("metaLabel")
        note.setWordWrap(True)
        self._switch_host.addWidget(note)
        if presentation.switch_selected:
            reset = QPushButton("Return to observed field")
            reset.setEnabled(not presentation.frozen)
            reset.clicked.connect(self.controller.reset_switch_preview)
            self._switch_host.addWidget(reset, alignment=Qt.AlignLeft)

    def _set_attackers(self, presentation: HelperPresentation) -> None:
        selected = self.controller.selected_attacker_id or presentation.default_attacker_id()
        self._attacker_group = self._sync_choice_buttons(
            self._attacker_row,
            self._attacker_group,
            presentation.chips_us,
            selected,
            self._choose_attacker,
        )

    def _set_defenders(self, presentation: HelperPresentation) -> None:
        selected = self.controller.selected_defender_id or presentation.default_defender_id()
        self._defender_group = self._sync_choice_buttons(
            self._defender_row,
            self._defender_group,
            presentation.chips_us,
            selected,
            self._choose_defender,
        )

    def _sync_choice_buttons(self, row, group: QButtonGroup, chips, selected: str, choose) -> QButtonGroup:
        current: list[QPushButton] = []
        for index in range(row.count()):
            widget = row.itemAt(index).widget()
            if isinstance(widget, QPushButton):
                current.append(widget)
        wanted = [chip.entity_id for chip in chips]
        have = [button.property("entityId") for button in current]
        if have == wanted and len(current) == len(chips):
            for chip, button in zip(chips, current):
                button.blockSignals(True)
                button.setText(f"{chip.slot_title} · {chip.form_label}")
                button.setAccessibleName(chip.accessible_name)
                button.setChecked(chip.entity_id == selected)
                button.blockSignals(False)
                if self._reference_host is not None:
                    self._reference_host.attach(button, chip.entity_id)
            return group
        self._clear_layout(row)
        group = QButtonGroup(self)
        group.setExclusive(True)
        for chip in chips:
            button = QPushButton(f"{chip.slot_title} · {chip.form_label}")
            button.setCheckable(True)
            button.setAutoDefault(False)
            button.setDefault(False)
            button.setFocusPolicy(Qt.NoFocus)
            button.setProperty("entityId", chip.entity_id)
            button.setAccessibleName(chip.accessible_name)
            button.setChecked(chip.entity_id == selected)
            button.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
            button.clicked.connect(lambda checked=False, entity=chip.entity_id: choose(entity))
            group.addButton(button)
            row.addWidget(button)
            if self._reference_host is not None:
                self._reference_host.attach(button, chip.entity_id)
        return group

    def _render_damage(self, presentation: HelperPresentation, attacker_id: str) -> None:
        rows = presentation.damage_rows(attacker_id)
        selected_label = next((bundle.label for bundle in presentation.sets.bundles if bundle.selected), "Current candidate")
        caption = f"Selected set · {selected_label}"
        if presentation.mega_scenario_label:
            caption += "\n" + presentation.mega_scenario_label
        if presentation.population_coverage_caption:
            caption += "\n" + presentation.population_coverage_caption.split("\n")[0]
        self._grid_caption.setText(caption)
        self._coverage.setText(presentation.population_coverage_caption)
        target_ids = tuple(chip.entity_id for chip in presentation.chips_them)
        previous_rows = getattr(self, "_damage_rendered_rows", ())
        same_shape = (
            getattr(self, "_rendered_attacker_id", None) == attacker_id
            and getattr(self, "_damage_target_ids", ()) == target_ids
            and len(previous_rows) == len(rows)
            and all(
                old.view_id == new.view_id
                and old.target_scope == new.target_scope
                and bool(old.spread_label) == bool(new.spread_label)
                and tuple((cell.view_id, cell.status_move, cell.has_numeric_damage) for cell in old.cells)
                == tuple((cell.view_id, cell.status_move, cell.has_numeric_damage) for cell in new.cells)
                for old, new in zip(previous_rows, rows)
            )
        )
        if same_shape and rows:
            for chip, label in zip(presentation.chips_them, self._damage_header_labels):
                if label.text() != chip.form_label:
                    label.setText(chip.form_label)
            for row in rows:
                name, meta, spread = self._damage_row_labels[row.view_id]
                if name.text() != row.move_label:
                    name.setText(row.move_label)
                meta_text = self._damage_meta_text(row)
                if meta.text() != meta_text:
                    meta.setText(meta_text)
                if spread is not None and spread.text() != row.spread_label:
                    spread.setText(row.spread_label)
                for cell in row.cells:
                    self._update_damage_button(self._damage_buttons[cell.view_id], cell,
                                               self.controller.inspected_cell_id)
            self._damage_rendered_rows = rows
            return
        self._rendered_attacker_id = attacker_id
        self._damage_rendered_rows = rows
        self._damage_target_ids = target_ids
        self._damage_row_labels = {}
        self._damage_buttons = {}
        self._damage_header_labels = []
        self._clear_layout(self._damage_host)
        header = QHBoxLayout()
        move_h = QLabel("Move")
        move_h.setObjectName("metaLabel")
        header.addWidget(move_h, 3)
        for chip in presentation.chips_them:
            label = QLabel(chip.form_label)
            label.setObjectName("metaLabel")
            label.setAlignment(Qt.AlignRight | Qt.AlignTop)
            label.setWordWrap(True)
            label.setFocusPolicy(Qt.NoFocus)
            header.addWidget(label, 4)
            self._damage_header_labels.append(label)
        if not presentation.chips_them:
            header.addWidget(QLabel(""), 8)
        self._damage_host.addLayout(header)
        if not rows:
            empty = QLabel(presentation.damage_empty_label)
            empty.setObjectName("metaLabel")
            empty.setWordWrap(True)
            self._damage_host.addWidget(empty)
        for row in rows:
            self._damage_host.addLayout(self._damage_row(row, presentation))

    @staticmethod
    def _damage_meta_text(row: DamageRowView) -> str:
        type_bits = [row.move_type] if row.move_type else []
        if row.target_scope == "self":
            type_bits.append("self")
        elif row.is_spread:
            type_bits.append("spread")
        elif row.target_scope == "unknown":
            type_bits.append("scope unknown")
        if row.cells and row.cells[0].status_move:
            type_bits.append("status")
        return " · ".join(part for part in type_bits if part)

    def _damage_row(self, row: DamageRowView, presentation: HelperPresentation) -> QHBoxLayout:
        layout = QHBoxLayout()
        name = QLabel(row.move_label)
        name.setWordWrap(True)
        name.setMinimumWidth(72)
        name.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
        meta = QLabel(self._damage_meta_text(row))
        meta.setObjectName("metaLabel")
        column = QVBoxLayout()
        column.addWidget(name)
        column.addWidget(meta)
        spread = None
        if row.spread_label:
            spread = QLabel(row.spread_label)
            spread.setObjectName("metaLabel")
            column.addWidget(spread)
        self._damage_row_labels[row.view_id] = (name, meta, spread)
        holder = QWidget()
        holder.setMinimumWidth(72)
        holder.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
        holder.setLayout(column)
        layout.addWidget(holder, 3)
        inspected = self.controller.inspected_cell_id
        if row.target_scope in {"self", "ally"} and row.cells:
            layout.addWidget(self._damage_button(row.cells[0], inspected), 8)
        else:
            by_target = {cell.target_id: cell for cell in row.cells}
            for chip in presentation.chips_them:
                cell = by_target.get(chip.entity_id)
                if cell is None:
                    layout.addWidget(QLabel("—"), 4)
                else:
                    layout.addWidget(self._damage_button(cell, inspected), 4)
        return layout

    def _damage_button(self, cell, inspected: str) -> QWidget:
        button = QPushButton()
        button.setObjectName("damageCell")
        button.setCheckable(True)
        button.setAutoDefault(False)
        button.setDefault(False)
        button.setFocusPolicy(Qt.NoFocus)
        button.setChecked(cell.view_id == inspected)
        button.setAccessibleName(cell.accessible_name)
        button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        inner = QVBoxLayout(button)
        inner.setContentsMargins(4, 4, 4, 4)
        status_parts = cell.primary_text.split(" · ", 1) if cell.status_move else [cell.primary_text]
        primary = QLabel(status_parts[0])
        primary.setObjectName("sectionLabel" if cell.status_move else "primaryNumber")
        primary.setAlignment(Qt.AlignRight)
        primary.setWordWrap(bool(cell.status_move))
        extra_parts = [part for part in (*status_parts[1:], cell.envelope_text, cell.ko_text) if part]
        extra = QLabel("\n".join(extra_parts))
        extra.setObjectName("metaLabel")
        extra.setAlignment(Qt.AlignRight)
        extra.setWordWrap(True)
        extra.setVisible(bool(extra_parts))
        inner.addWidget(primary)
        inner.addWidget(extra)
        button._primary_label = primary
        button._extra_label = extra
        button._range_mark = None
        if cell.has_numeric_damage:
            mark = RangeMark()
            mark.set_range(cell.range_low_pct, cell.range_high_pct)
            inner.addWidget(mark)
            button._range_mark = mark
        button.clicked.connect(lambda checked=False, view_id=cell.view_id: self._inspect_cell(view_id))
        if not hasattr(self, "_damage_buttons"):
            self._damage_buttons = {}
        self._damage_buttons[cell.view_id] = button
        return button

    @staticmethod
    def _update_damage_button(button: QPushButton, cell, inspected: str) -> None:
        button.setChecked(cell.view_id == inspected)
        if button.accessibleName() != cell.accessible_name:
            button.setAccessibleName(cell.accessible_name)
        status_parts = cell.primary_text.split(" · ", 1) if cell.status_move else [cell.primary_text]
        primary = button._primary_label
        if primary.text() != status_parts[0]:
            primary.setText(status_parts[0])
        extra_parts = [part for part in (*status_parts[1:], cell.envelope_text, cell.ko_text) if part]
        extra = button._extra_label
        extra_text = "\n".join(extra_parts)
        if extra.text() != extra_text:
            extra.setText(extra_text)
        if extra.isHidden() == bool(extra_parts):
            extra.setVisible(bool(extra_parts))
        if button._range_mark is not None:
            mark = button._range_mark
            if (mark.low, mark.high) != (cell.range_low_pct, cell.range_high_pct):
                mark.set_range(cell.range_low_pct, cell.range_high_pct)

    def _render_threats(self, presentation: HelperPresentation, defender_id: str) -> None:
        group = presentation.threat_group(defender_id)
        if group is None:
            self._rendered_defender_id = defender_id
            self._threat_rendered_group = None
            self._clear_layout(self._threats_host)
            self._survival.setText("No defender selected")
            return
        survival_lines = [f"{group.defender.title} · {group.defender.hp_text}", group.survival_text]
        if presentation.mega_scenario_label:
            survival_lines.append(presentation.mega_scenario_label)
        self._survival.setText("\n".join(survival_lines))
        previous = getattr(self, "_threat_rendered_group", None)
        same_shape = (
            getattr(self, "_rendered_defender_id", None) == defender_id
            and previous is not None
            and tuple(row.view_id for row in previous.revealed) == tuple(row.view_id for row in group.revealed)
            and tuple(row.view_id for row in previous.possible) == tuple(row.view_id for row in group.possible)
            and previous.empty_revealed_label == group.empty_revealed_label
        )
        if same_shape:
            for row in (*group.revealed, *group.possible):
                host, text, value = self._threat_row_widgets[row.view_id]
                new_text = f"<b>{row.title}</b><br><span>{row.subtitle}</span>"
                if text.text() != new_text:
                    text.setText(new_text)
                if value.text() != row.damage_text:
                    value.setText(row.damage_text)
                if host.accessibleName() != row.accessible_name:
                    host.setAccessibleName(row.accessible_name)
            self._threat_rendered_group = group
            return
        self._rendered_defender_id = defender_id
        self._threat_rendered_group = group
        self._threat_row_widgets = {}
        self._clear_layout(self._threats_host)
        self._threats_host.addWidget(self._section_label("Revealed"))
        if not group.revealed:
            empty = QLabel(group.empty_revealed_label)
            empty.setObjectName("metaLabel")
            empty.setWordWrap(True)
            self._threats_host.addWidget(empty)
        for row in group.revealed:
            self._threats_host.addWidget(self._threat_row(row))
        self._threats_host.addWidget(self._section_label("Possible"))
        if not group.possible:
            empty = QLabel("No modeled possible attacks for this defender.")
            empty.setObjectName("metaLabel")
            self._threats_host.addWidget(empty)
        for row in group.possible:
            self._threats_host.addWidget(self._threat_row(row))

    def _threat_row(self, row) -> QWidget:
        host = QFrame()
        layout = QHBoxLayout(host)
        layout.setContentsMargins(0, 8, 0, 8)
        text = QLabel(f"<b>{row.title}</b><br><span>{row.subtitle}</span>")
        text.setObjectName("metaLabel")
        text.setWordWrap(True)
        value = QPushButton(row.damage_text)
        value.setFlat(True)
        # Enter opens details; Space keeps the companion's existing Freeze shortcut.
        value.setAutoDefault(True)
        value.setAccessibleName(row.accessible_name)
        value.setToolTip("Inspect calculation inputs")
        value.clicked.connect(lambda checked=False, identity=row.view_id: self._inspect_cell(identity))
        value.setObjectName("primaryNumber")
        layout.addWidget(text, 1)
        layout.addWidget(value)
        host.setAccessibleName(row.accessible_name)
        self._threat_row_widgets[row.view_id] = (host, text, value)
        return host

    def _render_sets(self, presentation: HelperPresentation) -> None:
        sets = presentation.sets
        self._sets_mode.setText(sets.mode_label)
        self._sets_blurb.setText(sets.mode_blurb)
        previous = getattr(self, "_sets_rendered", None)
        same_shape = (
            previous is not None
            and tuple(item.hypothesis_id for item in previous.hypotheses)
            == tuple(item.hypothesis_id for item in sets.hypotheses)
            and tuple(bundle.bundle_id for bundle in previous.bundles)
            == tuple(bundle.bundle_id for bundle in sets.bundles)
            and bool(previous.source_attribution) == bool(sets.source_attribution)
            and all(
                bool(old.weight_text) == bool(new.weight_text)
                and bool(old.coverage_note) == bool(new.coverage_note)
                and len(old.members) == len(new.members)
                for old, new in zip(previous.bundles, sets.bundles)
            )
        )
        if same_shape:
            for item in sets.hypotheses:
                self._sets_hypothesis_widgets[item.hypothesis_id].setText(self._hypothesis_text(item))
            for bundle in sets.bundles:
                title, weight, cover, members, button = self._sets_bundle_widgets[bundle.bundle_id]
                title.setText(bundle.label)
                if weight is not None:
                    weight.setText(bundle.weight_text)
                if cover is not None:
                    cover.setText(bundle.coverage_note)
                for label, member in zip(members, bundle.members):
                    label.setText(self._bundle_member_text(member))
                button.setText("Showing these ranges" if bundle.selected else "Use for displayed ranges")
                button.setEnabled(not bundle.selected)
            if self._sets_source_widget is not None:
                self._sets_source_widget.setText(f"Source: {sets.source_attribution}")
            self._sets_rendered = sets
            return
        self._sets_rendered = sets
        self._sets_hypothesis_widgets = {}
        self._sets_bundle_widgets = {}
        self._sets_source_widget = None
        self._clear_layout(self._sets_host)
        if sets.hypotheses:
            self._sets_host.addWidget(self._section_label("Roster hypotheses"))
            for item in sets.hypotheses:
                label = QLabel(self._hypothesis_text(item))
                label.setObjectName("metaLabel")
                label.setWordWrap(True)
                self._sets_host.addWidget(label)
                self._sets_hypothesis_widgets[item.hypothesis_id] = label
        self._sets_host.addWidget(self._section_label("Calculation bundles"))
        for bundle in sets.bundles:
            block = QFrame()
            layout = QVBoxLayout(block)
            button = QPushButton("Use for displayed ranges" if not bundle.selected else "Showing these ranges")
            button.setEnabled(not bundle.selected)
            button.clicked.connect(lambda checked=False, bundle_id=bundle.bundle_id: self.controller.select_bundle(bundle_id))
            title = QLabel(bundle.label)
            title.setWordWrap(True)
            layout.addWidget(title)
            meta = None
            if bundle.weight_text:
                meta = QLabel(bundle.weight_text)
                meta.setObjectName("metaLabel")
                layout.addWidget(meta)
            cover = None
            if bundle.coverage_note:
                cover = QLabel(bundle.coverage_note)
                cover.setObjectName("metaLabel")
                cover.setWordWrap(True)
                layout.addWidget(cover)
            member_labels = []
            for member in bundle.members:
                line = QLabel(self._bundle_member_text(member))
                line.setObjectName("metaLabel")
                line.setWordWrap(True)
                layout.addWidget(line)
                member_labels.append(line)
            layout.addWidget(button, alignment=Qt.AlignLeft)
            self._sets_host.addWidget(block)
            self._sets_bundle_widgets[bundle.bundle_id] = (title, meta, cover, member_labels, button)
        if sets.source_attribution:
            source = QLabel(f"Source: {sets.source_attribution}")
            source.setObjectName("metaLabel")
            self._sets_host.addWidget(source)
            self._sets_source_widget = source

    @staticmethod
    def _hypothesis_text(item) -> str:
        return (f"<b>{item.roster_name}</b><br>{item.match_category} · {item.members_summary}<br>"
                + "; ".join(item.match_reasons[:3]))

    @staticmethod
    def _bundle_member_text(member) -> str:
        mega = f" · {member.assumed_mega_label}" if member.assumed_mega_label else ""
        return (f"{member.species}: {member.spread_text} · {member.item or 'item unknown'} · "
                f"{member.ability or 'ability unknown'}{mega} · {member.provenance_label}")

    def _render_details(self, presentation: HelperPresentation) -> None:
        detail = None
        if self.controller.inspected_cell_id:
            detail = detail_for_cell(presentation, self.controller.inspected_cell_id, self._detail_hit_mode.currentData())
        elif self.controller.inspected_speed_id:
            detail = detail_for_speed(presentation, self.controller.inspected_speed_id)
        self._current_copy = detail.copy_text if detail else ""
        self._detail_hit_mode.setVisible(bool(self.controller.inspected_cell_id))
        self._export_receipt_btn.setEnabled(presentation.receipt is not None)
        if detail is None:
            self._inspector_frame.setVisible(False)
            return
        self._inspector_frame.setVisible(True)
        self._detail_title.setText(detail.title)
        self._detail_primary.setText(detail.primary)
        self._detail_body.setText("\n".join(detail.body_lines))

    def _detail_mode_changed(self, _index):
        if self._presentation is not None:
            self._render_details(self._presentation)
            from .localization import translate_tree
            translate_tree(self._inspector_frame)

    def _update_receipt_status(self):
        state = self.controller.receipt_recorder.status()
        label = "Local receipts: on" if state.enabled else "Local receipts: off"
        if state.failed:
            label = "Local receipts: write failed"
        elif state.dropped:
            label = "Local receipts: queue limit reached"
        self._receipt_status.setText(tr(label))
        self._receipt_status.setToolTip(tr("Local only; replay recording is off. Written: {written} · Queued: {queued} · Dropped: {dropped} · Failed: {failed} · Exported: {exported}").format(
            written=state.written, queued=state.queued, dropped=state.dropped, failed=state.failed, exported=state.exported))

    def _export_receipt(self):
        receipt = self._presentation.receipt
        if receipt is None:
            return
        from config.helper_paths import user_root
        from pathlib import Path
        destination, _ = QFileDialog.getSaveFileName(self, tr("Export calculation receipt…"),
            str(user_root() / "calculation_receipts" / f"{receipt.receipt_id}.json"), "JSON (*.json)")
        if destination:
            self.controller.receipt_recorder.export(receipt, Path(destination))

    def _fit_tabs(self) -> None:
        """Grow the tab page with its rows so only the companion column scrolls."""

        if refresh_trace.enabled():
            self._trace_layout_passes = getattr(self, "_trace_layout_passes", 0) + 1

        tabs = getattr(self, "_tabs_widget", None)
        if tabs is None:
            return
        page = tabs.currentWidget()
        if page is None:
            return
        if page.layout() is not None:
            page.layout().activate()
        needed = tabs._fitted_height()
        if self._expanded_battle_key is not None:
            index = tabs.currentIndex()
            needed = max(self._expanded_tab_heights.get(index, 0), needed)
            self._expanded_tab_heights[index] = needed
        self._expanded_tab_height = needed
        if tabs.minimumHeight() != needed or tabs.maximumHeight() != needed:
            tabs.setMinimumHeight(needed)
            tabs.setMaximumHeight(needed)
            tabs.updateGeometry()

    def _track_battle_layout(self, presentation: HelperPresentation) -> None:
        """Hold the expanded battle layout through transient sparse packets."""

        if self._expanded_source_generation != presentation.source_generation:
            self._expanded_source_generation = presentation.source_generation
            self._clear_expanded_layout()
        key = (presentation.session_id, presentation.battle_id, presentation.lifecycle_epoch,
               presentation.format_id)
        if presentation.match_stage in {"battle", "preview"} and any(key):
            if key != self._expanded_battle_key:
                self._expanded_battle_key = key
                self._expanded_tab_height = 0
                self._expanded_tab_heights.clear()
                self._content_root.setMinimumHeight(0)
        elif presentation.match_stage == "ended":
            self._clear_expanded_layout()

    def _clear_expanded_layout(self) -> None:
        self._expanded_battle_key = None
        self._expanded_tab_height = 0
        self._expanded_tab_heights.clear()
        self._content_root.setMinimumHeight(0)

    def _section_label(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("sectionLabel")
        return label

    def _discard(self, widget: QWidget) -> None:
        if refresh_trace.enabled():
            self._trace_discarded = getattr(self, "_trace_discarded", 0) + 1
        widget.hide()
        widget.setParent(None)
        widget.deleteLater()

    def _clear_layout(self, layout) -> None:
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            child = item.layout()
            if widget is not None:
                self._discard(widget)
            elif child is not None:
                self._clear_layout(child)

    # --- actions ------------------------------------------------------------

    def _choose_attacker(self, entity_id: str) -> None:
        self.controller.select_attacker(entity_id)
        for button in self._attacker_group.buttons():
            button.setChecked(button.property("entityId") == entity_id)
        self._render_damage(self._presentation, entity_id)
        self._fit_tabs()

    def _choose_defender(self, entity_id: str) -> None:
        self.controller.select_defender(entity_id)
        for button in self._defender_group.buttons():
            button.setChecked(button.property("entityId") == entity_id)
        self._render_threats(self._presentation, entity_id)
        self._fit_tabs()

    def _inspect_cell(self, view_id: str) -> None:
        self.controller.inspect_cell(view_id)
        self._render_damage(self._presentation, self.controller.selected_attacker_id or self._presentation.default_attacker_id())
        self._render_details(self._presentation)
        self.inspectionChanged.emit(view_id)
        if self.overlay is not None:
            self.overlay.apply_presentation(self._presentation, view_id)

    def _inspect_speed(self, view_id: str) -> None:
        self.controller.inspect_speed(view_id)
        self._render_details(self._presentation)

    def _on_companion_scroll(self, *_args) -> None:
        if self._reference_host is not None:
            self._reference_host.note_scroll()

    def _close_details(self) -> None:
        if self._reference_host is not None and self._reference_host.is_open():
            self._reference_host.dismiss()
            return
        if self.overlay is not None and self.overlay.layout_mode:
            self.overlay.set_layout_mode(False)
            return
        self.controller.inspect_cell("")
        self._inspector_frame.setVisible(False)

    def _copy_detail(self) -> None:
        if self._current_copy:
            QGuiApplication.clipboard().setText(self._current_copy)

    def _open_board(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, tr("Open board spec"), "", "JSON (*.json)")
        if path:
            self.controller.open_spec(path)

    def _open_replay(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, tr("Open replay"), "", "JSON / JSONL (*.json *.jsonl)")
        if path:
            self.controller.open_replay(path)

    def _open_direct_journal(self) -> None:
        from config.helper_paths import working_root

        path, _ = QFileDialog.getOpenFileName(
            self, tr("Open direct journal"), str(working_root() / "logs" / "direct_reader"),
            tr("Journals (*.jsonl *.jsonl.xz);;All (*)")
        )
        if not path:
            return
        try:
            self.controller.open_direct_journal(path)
        except Exception as exc:
            QMessageBox.warning(self, "Direct journal", str(exc))

    def _follow_direct_journal(self) -> None:
        path = QFileDialog.getExistingDirectory(self, tr("Follow direct journal session"))
        if not path:
            return
        try:
            self.controller.open_direct_follow(path)
        except Exception as exc:
            QMessageBox.warning(self, "Follow direct journal", str(exc))

    def _show_assumptions(self) -> None:
        text = "\n".join(self._presentation.assumptions) or "No assumptions listed."
        QMessageBox.information(self, "Assumptions", text)

    def _diagnostics(self) -> None:
        presentation = self._presentation
        lines = [
            f"source: {presentation.source_kind} {presentation.source_health.source}",
            f"battle: {presentation.battle_id} seq {presentation.sequence}",
            f"fingerprint: {presentation.fingerprint}",
            f"revision: {presentation.request_revision} gen {presentation.source_generation}",
            f"engine: {presentation.engine_version or presentation.engine_error or 'n/a'}",
            f"timings_ms: {dict(presentation.timings_ms)}",
            f"format: {presentation.format_label} (current {presentation.current_regulation_label})",
        ]
        QMessageBox.information(self, "Diagnostics", "\n".join(lines))

    def _show_overlay(self) -> None:
        if self.overlay is None:
            self.overlay = CompactOverlay()
            restore_geometry(self.overlay, "compact")
        self.overlay.apply_presentation(self._presentation, self.controller.inspected_cell_id)
        self.overlay.show()

    def _layout_overlay(self) -> None:
        self._show_overlay()
        if self.overlay is not None:
            self.overlay.set_layout_mode(True)

    def _toggle_on_top(self, checked: bool) -> None:
        flags = self.windowFlags()
        if checked:
            self.setWindowFlags(flags | Qt.WindowStaysOnTopHint)
        else:
            self.setWindowFlags(flags & ~Qt.WindowStaysOnTopHint)
        self.show()

    def _pick_window(self) -> None:
        windows = self.anchor.list_windows()
        if not windows:
            QMessageBox.information(self, "Attach", "No other windows were found.")
            return
        names = "\n".join(f"{index + 1}. {item.title}" for index, item in enumerate(windows[:12]))
        QMessageBox.information(
            self,
            "Attach",
            "Window attachment remembers the selected process only while it stays valid.\n"
            "The emulator is never moved.\n\n"
            + names
            + "\n\nDefault placement is an external companion. Compact interior placement is opt-in from Arrange.",
        )
        if windows:
            self.anchor.remember(windows[0])
            geo = self.anchor.suggest_companion_geometry(windows[0])
            if geo is not None:
                self.setGeometry(geo)
