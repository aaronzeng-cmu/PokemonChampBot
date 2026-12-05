"""Custom painting for damage cells and compact speed marks."""

from __future__ import annotations

from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import QStyledItemDelegate, QStyle, QStyleOptionViewItem, QWidget

from .presentation import DamageCellView
from .theme import ACCENT, CAUTION, LINE, SECONDARY, SELECTED_FILL, TEXT


class DamageCellDelegate(QStyledItemDelegate):
    """Primary percent, optional envelope, and a 0–100% range mark."""

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index) -> None:
        cell = index.data(Qt.UserRole)
        if not isinstance(cell, DamageCellView) or index.column() == 0:
            super().paint(painter, option, index)
            return
        painter.save()
        rect = option.rect.adjusted(4, 6, -4, -6)
        selected = bool(option.state & QStyle.State_Selected)
        if selected:
            painter.fillRect(option.rect, QColor(SELECTED_FILL))
            painter.setPen(QPen(QColor(ACCENT), 2))
            painter.drawLine(option.rect.bottomLeft(), option.rect.bottomRight())
        self._paint_range(painter, option.rect, cell)
        painter.setPen(QColor(TEXT))
        font = QFont(option.font)
        font.setPixelSize(18)
        font.setWeight(QFont.DemiBold)
        painter.setFont(font)
        painter.drawText(rect.adjusted(0, 0, 0, -28), Qt.AlignRight | Qt.AlignTop, cell.primary_text)
        painter.setPen(QColor(SECONDARY))
        small = QFont(option.font)
        small.setPixelSize(11)
        painter.setFont(small)
        extra = cell.envelope_text or cell.ko_text
        if extra:
            painter.drawText(rect.adjusted(0, 22, 0, 0), Qt.AlignRight | Qt.AlignTop, extra)
        painter.restore()

    def _paint_range(self, painter: QPainter, rect: QRect, cell: DamageCellView) -> None:
        if not cell.has_numeric_damage or cell.range_low_pct is None or cell.range_high_pct is None:
            return
        bar = QRect(rect.left() + 8, rect.bottom() - 10, rect.width() - 16, 4)
        painter.fillRect(bar, QColor(LINE))
        low = max(0.0, min(100.0, cell.range_low_pct)) / 100.0
        high = max(0.0, min(100.0, cell.range_high_pct)) / 100.0
        filled = QRect(
            bar.left() + int(bar.width() * low),
            bar.top(),
            max(2, int(bar.width() * (high - low))),
            bar.height(),
        )
        color = QColor(CAUTION if (cell.actual_high_pct or 0) >= 100 else ACCENT)
        painter.fillRect(filled, color)

    def sizeHint(self, option, index):
        size = super().sizeHint(option, index)
        if index.column() != 0:
            size.setHeight(max(size.height(), 72))
        return size


class RangeMark(QWidget):
    """Standalone 0–100% mark used by button-style damage cells."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.low = 0.0
        self.high = 0.0
        self.setFixedHeight(6)

    def set_range(self, low: float | None, high: float | None) -> None:
        self.low = 0.0 if low is None else max(0.0, min(100.0, low))
        self.high = 0.0 if high is None else max(0.0, min(100.0, high))
        self.update()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(LINE))
        width = self.width()
        left = int(width * (self.low / 100.0))
        right = int(width * (self.high / 100.0))
        painter.fillRect(left, 0, max(2, right - left), self.height(), QColor(ACCENT))
