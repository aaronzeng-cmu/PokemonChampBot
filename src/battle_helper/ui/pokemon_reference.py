"""Reusable Pokémon reference card and the painted Effective Speed line.

Widgets bind to :class:`HelperPresentation` / :class:`PokemonReference`. Hover
does not steal focus, does not touch the engine, and never fetches. Compact
click-through must keep ``interactive=False``.
"""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QEvent, QObject, QPoint, QRect, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QCursor, QFont, QMouseEvent, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .presentation import (
    HelperPresentation,
    PokemonReference,
    pokemon_icon_path,
)
from ..dex import DESCRIPTION_UNAVAILABLE
from .speed_line import (
    SpeedAxisDomain,
    SpeedLineLayout,
    SpeedMarkLayout,
    battle_domain_key,
    layout_speed_line,
    reserved_speed_line_height,
)
from .theme import ACCENT, LINE, OPP, OWN, PANEL, RAISED, SECONDARY, SELECTED_FILL, TEXT
from .window_anchor import _has_real_window_system

HOVER_DELAY_MS = 200
EXIT_DELAY_MS = 180
SCROLL_IDLE_MS = 280
CARD_WIDTH = 300
ICON_CACHE: dict[tuple[str, int], QPixmap] = {}


def _widget_alive(widget: QWidget | None) -> bool:
    """False when the Python wrapper outlives a deleted Qt object."""

    if widget is None:
        return False
    try:
        from shiboken6 import isValid
    except Exception:
        isValid = None
    if isValid is not None:
        try:
            return bool(isValid(widget))
        except Exception:
            return False
    try:
        widget.objectName()
    except RuntimeError:
        return False
    return True


def load_pokemon_icon(species_or_key: str, size: int) -> QPixmap | None:
    """Local form-specific pixmap. Missing keys stay missing."""
    cache_key = (species_or_key, size)
    cached = ICON_CACHE.get(cache_key)
    if cached is not None:
        return cached
    path = pokemon_icon_path(species_or_key)
    if path is None:
        as_file = Path(species_or_key)
        if as_file.suffix.lower() == ".png" and as_file.is_file():
            path = as_file
        else:
            from .presentation import POKEMON_ICON_DIR

            candidate = POKEMON_ICON_DIR / f"{species_or_key}.png"
            path = candidate if candidate.is_file() else None
    if path is None:
        return None
    pixmap = QPixmap(str(path))
    if pixmap.isNull():
        return None
    scaled = pixmap.scaled(size, size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    ICON_CACHE[cache_key] = scaled
    return scaled


def fallback_icon(label: str, size: int, *, opponent: bool) -> QPixmap:
    """Named letter badge; never a different species' sprite."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.Antialiasing)
    color = QColor(OPP if opponent else OWN)
    painter.setPen(QPen(color, 2))
    painter.setBrush(QColor(PANEL))
    painter.drawEllipse(1, 1, size - 2, size - 2)
    painter.setPen(QColor(TEXT))
    font = QFont()
    font.setPixelSize(max(10, size // 2))
    font.setBold(True)
    painter.setFont(font)
    letter = (label or "?").strip()[:1].upper() or "?"
    painter.drawText(QRect(0, 0, size, size), Qt.AlignCenter, letter)
    painter.end()
    return pixmap


class PokemonReferenceCard(QFrame):
    dismissed = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent, Qt.Tool | Qt.FramelessWindowHint | Qt.WindowDoesNotAcceptFocus)
        self.setObjectName("pokeCard")
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WA_DeleteOnClose, True)
        self.setFocusPolicy(Qt.NoFocus)
        self.setFixedWidth(CARD_WIDTH)
        self.pinned = False
        self.reference_key = ""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(6)
        header = QHBoxLayout()
        self._icon = QLabel()
        self._icon.setFixedSize(40, 40)
        self._title = QLabel()
        self._title.setWordWrap(True)
        self._side = QLabel()
        self._side.setObjectName("metaLabel")
        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        title_col.addWidget(self._title)
        title_col.addWidget(self._side)
        header.addWidget(self._icon)
        header.addLayout(title_col, 1)
        layout.addLayout(header)
        self._ability = QLabel()
        self._ability.setWordWrap(True)
        self._ability_basis = QLabel()
        self._ability_basis.setObjectName("metaLabel")
        self._ability_basis.setWordWrap(True)
        self._effect = QLabel()
        self._effect.setObjectName("metaLabel")
        self._effect.setWordWrap(True)
        layout.addWidget(self._ability)
        layout.addWidget(self._ability_basis)
        layout.addWidget(self._effect)
        self._possible = QLabel()
        self._possible.setObjectName("metaLabel")
        self._possible.setWordWrap(True)
        self._possible.setVisible(False)
        layout.addWidget(self._possible)
        stats_label = QLabel("Base stats · species/form")
        stats_label.setObjectName("metaLabel")
        layout.addWidget(stats_label)
        self._stats = QGridLayout()
        self._stats.setHorizontalSpacing(8)
        self._stats.setVerticalSpacing(8)
        self._stat_labels: list[QLabel] = []
        self._stat_values: list[QLabel] = []
        for index in range(6):
            cell = QFrame()
            cell.setObjectName("statCell")
            cell_layout = QVBoxLayout(cell)
            cell_layout.setContentsMargins(6, 6, 6, 6)
            cell_layout.setSpacing(0)
            name = QLabel()
            name.setObjectName("metaLabel")
            value = QLabel()
            value.setObjectName("primaryNumber")
            cell_layout.addWidget(name)
            cell_layout.addWidget(value)
            self._stat_labels.append(name)
            self._stat_values.append(value)
            self._stats.addWidget(cell, index // 3, index % 3)
        layout.addLayout(self._stats)
        self._mega = QLabel()
        self._mega.setObjectName("cautionLabel")
        self._mega.setWordWrap(True)
        self._mega.setVisible(False)
        layout.addWidget(self._mega)
        self._speed = QLabel()
        self._speed.setObjectName("metaLabel")
        self._speed.setWordWrap(True)
        layout.addWidget(self._speed)
        self._close = QPushButton("Close")
        self._close.setFocusPolicy(Qt.TabFocus)
        self._close.clicked.connect(self._on_close)
        layout.addWidget(self._close, alignment=Qt.AlignLeft)
        self.hide()

    def bind(self, reference: PokemonReference) -> None:
        if getattr(self, "_bound_reference", None) == reference:
            return
        self._bound_reference = reference
        self.reference_key = reference.reference_key
        pixmap = load_pokemon_icon(reference.icon_key or reference.species, 32)
        if pixmap is None:
            pixmap = fallback_icon(reference.form_label, 32, opponent=reference.side == "them")
        self._icon.setPixmap(pixmap)
        self._icon.setAccessibleName(reference.form_label)
        self._title.setText(reference.form_label)
        self._side.setText(reference.side_slot_text)
        ability_title = f"Ability · {reference.ability_name}"
        if reference.ability_assumed:
            ability_title += "  (Assumed)"
        self._ability.setText(ability_title)
        self._ability_basis.setText(reference.ability_provenance)
        self._effect.setText(reference.ability_effect or DESCRIPTION_UNAVAILABLE)
        if reference.ability_unknown and reference.possible_abilities:
            self._possible.setText("Possible: " + ", ".join(reference.possible_abilities))
            self._possible.setVisible(True)
        elif reference.ability_changed and reference.possible_abilities:
            self._possible.setText(
                "Changed or copied; ordinary abilities: " + ", ".join(reference.possible_abilities)
            )
            self._possible.setVisible(True)
        elif reference.ability_suppressed:
            self._possible.setText("Ability is suppressed.")
            self._possible.setVisible(True)
        else:
            self._possible.setVisible(False)
        stats = reference.base_stats or tuple((label, None) for label in ("HP", "Atk", "Def", "SpA", "SpD", "Spe"))
        for index, (label, value) in enumerate(stats):
            self._stat_labels[index].setText(label)
            self._stat_values[index].setText("—" if value is None else str(value))
        if reference.assumed_mega:
            mega_bits = [reference.assumed_mega_label]
            if reference.assumed_mega_stats:
                mega_bits.append(
                    " ".join(
                        f"{label} {value if value is not None else '—'}"
                        for label, value in reference.assumed_mega_stats
                    )
                )
            self._mega.setText(" · ".join(part for part in mega_bits if part))
            self._mega.setVisible(True)
        else:
            self._mega.setVisible(False)
        speed_bits = [f"Effective Speed: {reference.effective_speed_text or 'Unavailable'}"]
        if reference.effective_speed_modifiers:
            speed_bits.append(", ".join(reference.effective_speed_modifiers))
        speed_bits.append("Base stats exclude investment and battle modifiers.")
        self._speed.setText(" ".join(speed_bits))
        self.setAccessibleName(f"Pokémon reference, {reference.form_label}, {reference.side_slot_text}")
        self.adjustSize()

    def _on_close(self) -> None:
        self.pinned = False
        self.hide()
        self.dismissed.emit()


class PokemonReferenceHost(QObject):
    """Hover/focus/click card shared by the speed line, chips, and labels."""

    # Class defaults so Shiboken wrappers / mid-init instances never AttributeError.
    _card = None
    _window = None
    _enabled = True
    _app_filter = False
    _rebuilding = False
    _scrolling = False
    _hover_armed = True
    _hover_anchor: QPoint | None = None

    def __init__(self, window: QWidget) -> None:
        self._window = window
        self._card = None
        self._presentation: HelperPresentation | None = None
        self._enabled = True
        self._anchor: QWidget | None = None
        self._pending_id = ""
        self._app_filter = False
        self._rebuilding = False
        self._scrolling = False
        self._hover_armed = True
        self._hover_anchor = None
        super().__init__(window)
        self._hover = QTimer(self)
        self._hover.setSingleShot(True)
        self._hover.setInterval(HOVER_DELAY_MS)
        self._hover.timeout.connect(self._show_pending)
        self._exit = QTimer(self)
        self._exit.setSingleShot(True)
        self._exit.setInterval(EXIT_DELAY_MS)
        self._exit.timeout.connect(self._hide_unless_pinned)
        self._scroll_idle = QTimer(self)
        self._scroll_idle.setSingleShot(True)
        self._scroll_idle.setInterval(SCROLL_IDLE_MS)
        self._scroll_idle.timeout.connect(self._end_scroll)
        self._card = PokemonReferenceCard(window)
        self._card.dismissed.connect(self.dismiss)
        self._card.installEventFilter(self)

    def shutdown(self) -> None:
        self.dismiss()
        self._set_app_filter(False)
        idle = getattr(self, "_scroll_idle", None)
        if idle is not None:
            idle.stop()
        card = getattr(self, "_card", None)
        if card is not None:
            try:
                card.removeEventFilter(self)
                card.close()
                # Keep QObject ownership with the companion through close.
                # Detaching this native Qt.Tool first leaves an
                # orphaned Windows window whose Python wrapper can disappear
                # before Qt destroys it, corrupting the heap on a later widget
                # construction. WA_DeleteOnClose owns the one deletion path.
            except RuntimeError:
                pass
        self._card = None

    @property
    def card(self) -> PokemonReferenceCard:
        assert self._card is not None
        return self._card

    def is_open(self) -> bool:
        return self._card is not None and self._card.isVisible()

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = enabled
        if not enabled:
            self.dismiss()

    def set_presentation(self, presentation: HelperPresentation) -> None:
        self._presentation = presentation
        self._forget_dead_anchor()
        card = self._card
        if card is None or not _widget_alive(card) or not card.isVisible() or not card.reference_key:
            return
        current = presentation.reference_by_key(card.reference_key)
        if current is None:
            current = self._reference(self._pending_id) if self._pending_id else None
        if current is None:
            # Keep the last bound card through a rebuild. Dismissing here makes
            # the Qt.Tool window flicker when live packets recreate widgets.
            return
        same = card.reference_key == current.reference_key
        card.bind(current)
        if same:
            return
        if _widget_alive(self._anchor):
            self._place(self._anchor)

    def begin_rebuild(self) -> None:
        self._rebuilding = True
        self._hover_armed = False
        self._hover.stop()
        self._exit.stop()

    def end_rebuild(self) -> None:
        self._rebuilding = False
        self._hover_armed = False
        self._hover_anchor = QCursor.pos()
        self._forget_dead_anchor()

    def note_scroll(self) -> None:
        """Hide the hover card while the companion column moves under the cursor."""

        self._scrolling = True
        hover = getattr(self, "_hover", None)
        if hover is not None:
            hover.stop()
        idle = getattr(self, "_scroll_idle", None)
        if idle is not None:
            idle.start()
        card = getattr(self, "_card", None)
        if card is not None and _widget_alive(card) and not card.pinned:
            self._hide_unless_pinned()

    def _end_scroll(self) -> None:
        self._scrolling = False

    def attach(self, widget: QWidget, entity_id: str) -> None:
        if not _widget_alive(widget):
            return
        targets = [widget, *widget.findChildren(QWidget)]
        for target in targets:
            if not _widget_alive(target):
                continue
            target.setProperty("referenceEntityId", entity_id)
            target.installEventFilter(self)

    def pin(self, entity_id: str, anchor: QWidget | None = None) -> None:
        if not self._enabled or self._card is None or not _widget_alive(self._card):
            return
        reference = self._reference(entity_id)
        if reference is None:
            return
        self._hover.stop()
        self._exit.stop()
        self._card.pinned = True
        self._card.bind(reference)
        if _widget_alive(anchor):
            self._anchor = anchor
        elif not _widget_alive(self._anchor):
            self._anchor = None
        if _widget_alive(self._anchor):
            self._place(self._anchor)
        self._card.show()
        self._card.raise_()
        self._set_app_filter(True)

    def dismiss(self) -> None:
        hover = getattr(self, "_hover", None)
        exit_timer = getattr(self, "_exit", None)
        if hover is not None:
            hover.stop()
        if exit_timer is not None:
            exit_timer.stop()
        card = getattr(self, "_card", None)
        if card is None:
            self._set_app_filter(False)
            return
        card.pinned = False
        card.hide()
        card.reference_key = ""
        self._pending_id = ""
        self._set_app_filter(False)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        card = getattr(self, "_card", None)
        if card is None or not _widget_alive(card):
            return False
        etype = event.type()
        if etype in {QEvent.ChildAdded, QEvent.ChildRemoved, QEvent.ChildPolished, QEvent.Polish, QEvent.PolishRequest}:
            return False
        if watched is card:
            if etype == QEvent.Enter:
                self._exit.stop()
            elif etype == QEvent.Leave and not card.pinned and not self._rebuilding:
                self._exit.start()
            return False
        entity_id = ""
        try:
            entity_id = str(watched.property("referenceEntityId") or "")
        except RuntimeError:
            entity_id = ""
        if (
            etype == QEvent.MouseMove
            and isinstance(event, QMouseEvent)
            and entity_id
            and not self._rebuilding
            and not self._hover_armed
            and self._hover_anchor is not None
        ):
            delta = (event.globalPosition().toPoint() - self._hover_anchor).manhattanLength()
            if delta >= 8:
                self._hover_armed = True
                self._hover_anchor = None
                card = getattr(self, "_card", None)
                if card is not None and _widget_alive(card) and not card.pinned and not self._scrolling:
                    self._pending_id = entity_id
                    self._anchor = watched  # type: ignore[assignment]
                    self._exit.stop()
                    self._hover.start()
        if entity_id:
            if self._rebuilding or self._scrolling:
                return False
            if not self._hover_armed and etype in {QEvent.Enter, QEvent.Leave}:
                return False
            if etype == QEvent.Enter:
                self._pending_id = entity_id
                self._anchor = watched  # type: ignore[assignment]
                self._exit.stop()
                if card.pinned:
                    return False
                self._hover.start()
            elif etype == QEvent.Leave:
                self._hover.stop()
                if not card.pinned:
                    self._exit.start()
            elif etype == QEvent.FocusIn:
                self._pending_id = entity_id
                self._anchor = watched  # type: ignore[assignment]
                self._show_pending()
            elif etype == QEvent.FocusOut and not card.pinned:
                self._exit.start()
            elif etype == QEvent.MouseButtonPress and isinstance(event, QMouseEvent):
                if event.button() == Qt.LeftButton:
                    self.pin(entity_id, watched)  # type: ignore[arg-type]
            elif etype == QEvent.KeyPress and event.key() in {Qt.Key_Return, Qt.Key_Enter}:  # type: ignore[attr-defined]
                self.pin(entity_id, watched)  # type: ignore[arg-type]
                return True
        if etype == QEvent.KeyPress and event.key() == Qt.Key_Escape:  # type: ignore[attr-defined]
            if card.isVisible():
                self.dismiss()
                return True
        if etype == QEvent.MouseButtonPress and card.isVisible() and hasattr(event, "globalPosition"):
            pos = event.globalPosition().toPoint()  # type: ignore[attr-defined]
            card_rect = QRect(card.pos(), card.size())
            if not card_rect.contains(pos):
                window = getattr(self, "_window", None)
                widget = None
                if window is not None and _widget_alive(window):
                    widget = window.childAt(window.mapFromGlobal(pos))
                entity = ""
                if widget is not None and _widget_alive(widget):
                    try:
                        entity = str(widget.property("referenceEntityId") or "")
                    except RuntimeError:
                        entity = ""
                if not entity:
                    self.dismiss()
        return False

    def _forget_dead_anchor(self) -> None:
        if not _widget_alive(self._anchor):
            self._anchor = None

    def _set_app_filter(self, enabled: bool) -> None:
        app = QApplication.instance()
        if app is None or bool(getattr(self, "_app_filter", False)) == enabled:
            return
        if enabled:
            app.installEventFilter(self)
        else:
            app.removeEventFilter(self)
        self._app_filter = enabled

    def _reference(self, entity_id: str) -> PokemonReference | None:
        if self._presentation is None:
            return None
        return self._presentation.reference_for(entity_id)

    def _show_pending(self) -> None:
        card = self._card
        self._forget_dead_anchor()
        if self._scrolling:
            return
        if not self._enabled or card is None or not _widget_alive(card) or card.pinned:
            return
        reference = self._reference(self._pending_id)
        if reference is None or not _widget_alive(self._anchor):
            return
        card.bind(reference)
        self._place(self._anchor)
        if card.isVisible() and card.reference_key == reference.reference_key:
            self._set_app_filter(True)
            return
        card.show()
        card.raise_()
        self._set_app_filter(True)

    def _hide_unless_pinned(self) -> None:
        card = self._card
        if card is not None and _widget_alive(card) and not card.pinned:
            card.hide()
            self._set_app_filter(False)

    def _place(self, anchor: QWidget) -> None:
        card = self._card
        if card is None or not _widget_alive(card) or not _widget_alive(anchor):
            self._forget_dead_anchor()
            return
        try:
            if _has_real_window_system():
                screen_obj = anchor.screen()
                screen = (
                    screen_obj.availableGeometry()
                    if screen_obj is not None
                    else QRect(0, 0, 1920, 1080)
                )
            else:
                # Qt's Windows offscreen/minimal plugins expose synthetic
                # QScreen wrappers with unstable native lifetimes. Geometry is
                # irrelevant in headless tests, so use a deterministic canvas.
                screen = QRect(0, 0, 1920, 1080)
            card_size = card.sizeHint()
            width = min(320, max(280, card_size.width()))
            height = card_size.height()
            origin = anchor.mapToGlobal(QPoint(0, anchor.height()))
            x = min(max(screen.left() + 8, origin.x()), screen.right() - width - 8)
            y = origin.y() + 8
            if y + height > screen.bottom() - 8:
                above = anchor.mapToGlobal(QPoint(0, 0)).y() - height - 8
                y = max(screen.top() + 8, above)
            card.setFixedWidth(width)
            card.move(x, y)
        except RuntimeError:
            self._anchor = None


class SpeedIconButton(QToolButton):
    def __init__(self, mark: SpeedMarkLayout, parent=None) -> None:
        super().__init__(parent)
        self.mark = mark
        self.setObjectName("speedMon")
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.TabFocus)
        self.setAutoRaise(True)
        opponent = mark.side == "them"
        self.setProperty("opponent", opponent)
        pixmap = load_pokemon_icon(mark.icon_key or mark.species, 32)
        if pixmap is None or mark.icon_missing:
            pixmap = fallback_icon(mark.form_label, 32, opponent=opponent)
        self.setIcon(pixmap)
        self.setIconSize(QSize(32, 32))
        self.setText("")
        self.setToolButtonStyle(Qt.ToolButtonIconOnly)
        self.setAccessibleName(
            mark.accessible_name or f"{mark.form_label} Speed {mark.value_text}"
        )
        self.setFixedSize(42, 42)
        self.what_if_badge = QLabel("What-if", self)
        self.what_if_badge.setObjectName("whatIfBadge")
        self.what_if_badge.setStyleSheet(
            f"font-size: 8px; color: {TEXT}; background: {SELECTED_FILL}; "
            f"border: 1px solid {ACCENT}; border-radius: 3px;"
        )
        self.what_if_badge.setAlignment(Qt.AlignCenter)
        self.what_if_badge.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.what_if_badge.setGeometry(1, 29, 40, 12)
        self.what_if_badge.setVisible(mark.potential_mega)


class SpeedLineWidget(QWidget):
    """Shared numeric Effective Speed line for companion and compact views."""

    def __init__(self, *, compact: bool = False, interactive: bool = True, parent=None) -> None:
        super().__init__(parent)
        self.compact = compact
        self.interactive = interactive
        self._presentation: HelperPresentation | None = None
        self._layout: SpeedLineLayout | None = None
        self._domain: SpeedAxisDomain | None = None
        self._battle_key = ("", "", 0)
        self._host: PokemonReferenceHost | None = None
        self._buttons: dict[str, SpeedIconButton] = {}
        self._value_labels: dict[str, QLabel] = {}
        self._layout_signature = None
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        reserved = int(round(reserved_speed_line_height(compact=compact)))
        self.setFixedHeight(reserved)
        self.setFocusPolicy(Qt.NoFocus)

    def set_reference_host(self, host: PokemonReferenceHost | None) -> None:
        self._host = host

    def set_interactive(self, enabled: bool) -> None:
        self.interactive = enabled
        for button in self._buttons.values():
            button.setAttribute(Qt.WA_TransparentForMouseEvents, not enabled)
            button.setFocusPolicy(Qt.TabFocus if enabled else Qt.NoFocus)

    def set_presentation(self, presentation: HelperPresentation) -> None:
        self._presentation = presentation
        key = battle_domain_key(presentation.session_id, presentation.battle_id, presentation.lifecycle_epoch)
        if key != self._battle_key:
            self._domain = None
            self._layout = None
            self._layout_signature = None
            self._clear_buttons()
            self._battle_key = key
        self._relayout()

    def markers(self) -> dict[str, SpeedIconButton]:
        return dict(self._buttons)

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(420, self._reserved_height())

    def _reserved_height(self) -> int:
        return int(round(self._layout.height if self._layout is not None else reserved_speed_line_height(compact=self.compact)))

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._relayout()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        if self._presentation is None:
            painter.setPen(QColor(SECONDARY))
            painter.drawText(self.rect(), Qt.AlignCenter, "No Speed data")
            painter.end()
            return
        layout = self._layout
        blocked = self._presentation.advice_blocked or not self._presentation.speed_values
        if blocked and (layout is None or not layout.marks):
            painter.setPen(QColor(SECONDARY))
            painter.drawText(self.rect().adjusted(8, 8, -8, -8), Qt.AlignLeft | Qt.TextWordWrap, self._presentation.speed_empty_label)
            painter.end()
            return
        if layout is None:
            painter.end()
            return
        axis_y = layout.axis_y
        left = layout.plot_left
        right = layout.plot_left + layout.plot_width
        painter.setPen(QPen(QColor(LINE), 1))
        painter.drawLine(int(left), int(axis_y), int(right), int(axis_y))
        painter.setPen(QColor(SECONDARY))
        font = QFont(self.font())
        font.setPixelSize(10)
        painter.setFont(font)
        for tick in layout.ticks:
            x = left + tick.frac * layout.plot_width
            painter.drawLine(int(x), int(axis_y), int(x), int(axis_y + 6))
            painter.drawText(int(x - 16), int(axis_y + 8), 32, 14, Qt.AlignHCenter | Qt.AlignTop, tick.label)
        pitch = layout.lane_pitch
        for mark in layout.marks:
            x = left + mark.frac * layout.plot_width
            center_y = axis_y + mark.lane * pitch
            color = QColor(OPP if mark.side == "them" else OWN)
            if mark.is_interval and mark.frac_low is not None and mark.frac_high is not None:
                x0 = left + mark.frac_low * layout.plot_width
                x1 = left + mark.frac_high * layout.plot_width
                bar_y = axis_y + (10 if mark.lane > 0 else -16)
                path = QPainterPath()
                path.moveTo(x0, bar_y - 4)
                path.lineTo(x0, bar_y)
                path.lineTo(x1, bar_y)
                path.lineTo(x1, bar_y - 4)
                pen = QPen(color, 2, Qt.DashLine if mark.side == "them" else Qt.SolidLine)
                painter.setPen(pen)
                painter.drawPath(path)
            else:
                painter.setBrush(color)
                painter.setPen(Qt.NoPen)
                painter.drawEllipse(QPoint(int(x), int(axis_y)), 4, 4)
            painter.setPen(QPen(QColor(SECONDARY), 1,
                                Qt.DashLine if mark.potential_mega else Qt.SolidLine))
            leader_top = min(center_y, axis_y)
            leader_bot = max(center_y, axis_y)
            painter.drawLine(int(x), int(leader_top), int(x), int(leader_bot))
        painter.end()

    def _relayout(self) -> None:
        presentation = self._presentation
        signature = (
            presentation.speed_values if presentation is not None else (),
            presentation.trick_room if presentation is not None else False,
            presentation.advice_blocked if presentation is not None else False,
            presentation.speed_empty_label if presentation is not None else "",
            max(self.width(), 280), self.compact, self._battle_key,
        )
        if signature == self._layout_signature:
            return
        self._layout_signature = signature
        reserved = self._reserved_height()
        if self.height() != reserved:
            self.setFixedHeight(reserved)
        if presentation is None:
            self._layout = None
            self._clear_buttons()
            self.update()
            return
        if presentation.advice_blocked or not presentation.speed_values:
            # Keep the last plotted marks so a blocked refresh does not jump icons.
            self.update()
            return
        layout = layout_speed_line(
            presentation.speed_values,
            width=max(self.width(), 280),
            compact=self.compact,
            dpi_scale=1.0,
            trick_room=presentation.trick_room,
            previous_domain=self._domain,
            battle_key=self._battle_key,
        )
        self._layout = layout
        if self.height() != int(round(layout.height)):
            self.setFixedHeight(int(round(layout.height)))
        if layout.domain is not None:
            self._domain = layout.domain
        self._sync_buttons(layout)
        self.update()

    def _clear_buttons(self) -> None:
        for button in self._buttons.values():
            button.hide()
            button.setParent(None)
            button.deleteLater()
        self._buttons.clear()
        for label in self._value_labels.values():
            label.hide()
            label.setParent(None)
            label.deleteLater()
        self._value_labels.clear()

    def _sync_buttons(self, layout: SpeedLineLayout) -> None:
        seen: set[str] = set()
        pitch = layout.lane_pitch
        for mark in (*layout.marks, *layout.unknowns):
            seen.add(mark.entity_id)
            button = self._buttons.get(mark.entity_id)
            if button is None or button.mark.icon_key != mark.icon_key:
                if button is not None:
                    button.hide()
                    button.setParent(None)
                    button.deleteLater()
                button = SpeedIconButton(mark, self)
                self._buttons[mark.entity_id] = button
                if self._host is not None and not mark.potential_mega:
                    self._host.attach(button, mark.entity_id)
            button.mark = mark
            button.setAttribute(Qt.WA_TransparentForMouseEvents, not self.interactive)
            button.setFocusPolicy(Qt.TabFocus if self.interactive else Qt.NoFocus)
            outline = OPP if mark.side == "them" else OWN
            fill = SELECTED_FILL if mark.potential_mega else PANEL
            style = (
                f"QToolButton#speedMon {{ border: 2px solid {outline}; border-radius: 21px; background: {fill}; }}"
                f"QToolButton#speedMon:hover, QToolButton#speedMon:focus {{ background: {RAISED}; outline: 2px solid {ACCENT}; }}"
            )
            if button.styleSheet() != style:
                button.setStyleSheet(style)
            button.what_if_badge.setVisible(mark.potential_mega)
            if mark.is_unknown:
                index = list(layout.unknowns).index(mark)
                x = 8 + index * (layout.icon_target + 16)
                y = layout.height - layout.icon_target - 20
            else:
                x = layout.plot_left + mark.frac * layout.plot_width - layout.icon_target / 2.0
                y = layout.axis_y + mark.lane * pitch - layout.icon_target / 2.0
            geometry = QRect(int(x), int(y), layout.icon_target, layout.icon_target)
            if button.geometry() != geometry:
                button.setGeometry(geometry)
            if not button.isVisible():
                button.show()
            label = self._value_labels.get(mark.entity_id)
            if label is None:
                label = QLabel(self)
                label.setObjectName("metaLabel")
                label.setAlignment(Qt.AlignHCenter)
                self._value_labels[mark.entity_id] = label
            if label.text() != mark.value_text:
                label.setText(mark.value_text)
                label.adjustSize()
            position = QPoint(int(x + layout.icon_target / 2.0 - label.width() / 2.0), int(y + layout.icon_target + 2))
            if label.pos() != position:
                label.move(position)
            if not label.isVisible():
                label.show()
        for entity_id, button in list(self._buttons.items()):
            if entity_id not in seen:
                button.hide()
                button.setParent(None)
                button.deleteLater()
                del self._buttons[entity_id]
                extra = self._value_labels.pop(entity_id, None)
                if extra is not None:
                    extra.hide()
                    extra.setParent(None)
                    extra.deleteLater()
