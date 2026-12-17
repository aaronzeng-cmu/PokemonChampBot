"""Compact second view of the same presentation. Input-transparent in display mode."""

from __future__ import annotations

from PySide6.QtCore import Qt, QPoint
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QHBoxLayout, QLabel, QVBoxLayout, QWidget

from .pokemon_reference import PokemonReferenceHost, SpeedLineWidget
from .presentation import HelperPresentation, chrome_badge
from .theme import CAUTION, LINE
from .window_anchor import _has_real_window_system, save_geometry


class CompactOverlay(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.layout_mode = False
        self._drag_origin: QPoint | None = None
        self.setObjectName("overlayRoot")
        self.setWindowTitle("Battle helper compact")
        self.setMinimumSize(320, 360)
        self.resize(400, 400)
        self.setWindowFlags(Qt.Tool | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        font = self.font()
        font.setPixelSize(12)
        self.setFont(font)
        self._build()
        self.set_layout_mode(False)

    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(6)
        header = QHBoxLayout()
        title = QLabel("Battle helper")
        title.setObjectName("sectionLabel")
        self._badge = QLabel()
        self._badge.setObjectName("metaLabel")
        header.addWidget(title)
        header.addStretch(1)
        header.addWidget(self._badge)
        root.addLayout(header)
        self._speed_line = SpeedLineWidget(compact=True, interactive=False)
        root.addWidget(self._speed_line)
        self._reference_host = PokemonReferenceHost(self)
        self._speed_line.set_reference_host(self._reference_host)
        self._reference_host.set_enabled(False)
        self._move = QLabel("Select a move in companion")
        self._move.setWordWrap(True)
        root.addWidget(self._move)
        self._target_a = QLabel()
        self._target_b = QLabel()
        self._target_a.setObjectName("primaryNumber")
        self._target_b.setObjectName("primaryNumber")
        root.addWidget(self._target_a)
        root.addWidget(self._target_b)
        self._scope = QLabel()
        self._scope.setObjectName("metaLabel")
        self._scope.setWordWrap(True)
        root.addWidget(self._scope)

    def set_layout_mode(self, enabled: bool) -> None:
        self.layout_mode = enabled
        flags = Qt.Tool | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint
        if not enabled:
            flags |= Qt.WindowTransparentForInput
            self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
            self.setStyleSheet(f"QWidget#overlayRoot {{ border: 1px solid {LINE}; }}")
            self._speed_line.set_interactive(False)
            self._reference_host.set_enabled(False)
            self._reference_host.dismiss()
        else:
            self.setAttribute(Qt.WA_TransparentForMouseEvents, False)
            self.setStyleSheet(f"QWidget#overlayRoot {{ border: 2px solid {CAUTION}; }}")
            self._speed_line.set_interactive(True)
            self._reference_host.set_enabled(True)
        # Changing native window flags destroys/recreates the platform window.
        # The Windows offscreen backend corrupts its heap when this is repeated;
        # only the real desktop needs the OS-level click-through flag.
        if _has_real_window_system():
            self.setWindowFlags(flags)
        self.show()

    def apply_presentation(self, presentation: HelperPresentation, inspected_cell_id: str = "") -> None:
        self._badge.setText(f"{chrome_badge(presentation)} · {presentation.sequence}")
        self._speed_line.set_presentation(presentation)
        self._reference_host.set_presentation(presentation)
        if (presentation.display_state in {"stale", "integrity_lost", "engine_unavailable"}
                or presentation.source_health.stale or not presentation.source_health.integrity_ok):
            self._move.setText(f"{chrome_badge(presentation)} · calculations unavailable")
            self._target_a.setText("")
            self._target_b.setText("")
            self._scope.setText(presentation.footer_left)
            return
        cell = presentation.find_cell(inspected_cell_id) if inspected_cell_id else None
        if cell is None:
            if presentation.advice_blocked and (presentation.chips_us or presentation.chips_them):
                self._move.setText(presentation.footer_left)
                if presentation.chips_them:
                    us_text = " · ".join(
                        f"{chip.form_label}  {chip.hp_text}" for chip in presentation.chips_us
                    )
                    them_text = " · ".join(
                        f"{chip.form_label}  {chip.hp_text}" for chip in presentation.chips_them
                    )
                    self._target_a.setText(us_text)
                    self._target_b.setText(them_text)
                else:
                    lines = [f"{chip.form_label}  {chip.hp_text}" for chip in presentation.chips_us]
                    self._target_a.setText(lines[0] if lines else "")
                    self._target_b.setText(lines[1] if len(lines) > 1 else "")
            else:
                self._move.setText("Select a move in companion")
                self._target_a.setText("")
                self._target_b.setText("")
            self._scope.setText(" · ".join(chip.label for chip in presentation.conditions) or presentation.conditions_empty_label)
            return
        self._move.setText(f"{cell.attacker_label} · {cell.move_label}")
        rows = presentation.damage_rows(cell.attacker_id)
        row = next((item for item in rows if item.move_id == cell.move_id), None)
        if row and row.target_scope in {"self", "ally"}:
            self._target_a.setText(f"Self-target · {cell.primary_text}")
            self._target_b.setText("Not targeted")
        elif row:
            texts = [f"{item.target_label}: {item.primary_text}" for item in row.cells]
            self._target_a.setText(texts[0] if texts else "")
            self._target_b.setText(texts[1] if len(texts) > 1 else "")
        else:
            self._target_a.setText(f"{cell.target_label}: {cell.primary_text}")
            self._target_b.setText("")
        scope_bits = ["Selected set"]
        if presentation.conditions:
            scope_bits.append(presentation.conditions[0].effect)
        if cell.ko_text:
            scope_bits.append(cell.ko_text)
        self._scope.setText(" · ".join(scope_bits) or "Damage if it connects")

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self.layout_mode and event.button() == Qt.LeftButton:
            self._drag_origin = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self.layout_mode and self._drag_origin is not None:
            self.move(event.globalPosition().toPoint() - self._drag_origin)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._drag_origin = None
        super().mouseReleaseEvent(event)

    def closeEvent(self, event) -> None:
        save_geometry(self, "compact")
        if self._reference_host is not None:
            self._reference_host.shutdown()
        super().closeEvent(event)
