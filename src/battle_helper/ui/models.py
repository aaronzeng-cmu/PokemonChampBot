"""Qt item models for damage, threats, and calculation bundles."""

from __future__ import annotations

from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt

from .presentation import BundleView, DamageRowView, HelperPresentation, ThreatRowView


class DamageTableModel(QAbstractTableModel):
    """Moves × opposing slots for one attacker. Self-target rows have one column of data."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.rows: tuple[DamageRowView, ...] = ()
        self.headers: tuple[str, ...] = ("Move",)

    def set_rows(self, rows: tuple[DamageRowView, ...], headers: tuple[str, ...]) -> None:
        self.beginResetModel()
        self.rows = rows
        self.headers = headers or ("Move",)
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.headers)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role != Qt.DisplayRole or orientation != Qt.Horizontal:
            return None
        if 0 <= section < len(self.headers):
            return self.headers[section]
        return None

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid() or not (0 <= index.row() < len(self.rows)):
            return None
        row = self.rows[index.row()]
        column = index.column()
        if column == 0:
            if role == Qt.DisplayRole:
                return row.move_label
            if role == Qt.AccessibleTextRole:
                return f"{row.move_label}, {row.move_type}"
            return None
        cell_index = 0 if row.target_scope in {"self", "ally"} else column - 1
        if cell_index < 0 or cell_index >= len(row.cells):
            return None
        cell = row.cells[cell_index]
        if role == Qt.DisplayRole:
            return cell.primary_text
        if role == Qt.AccessibleTextRole:
            return cell.accessible_name
        if role == Qt.UserRole:
            return cell
        return None


class ThreatTableModel(QAbstractTableModel):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.rows: tuple[ThreatRowView, ...] = ()

    def set_rows(self, rows: tuple[ThreatRowView, ...]) -> None:
        self.beginResetModel()
        self.rows = rows
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else 2

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid() or not (0 <= index.row() < len(self.rows)):
            return None
        row = self.rows[index.row()]
        if role == Qt.UserRole:
            return row
        if role == Qt.AccessibleTextRole:
            return row.accessible_name
        if role != Qt.DisplayRole:
            return None
        if index.column() == 0:
            return f"{row.title}\n{row.subtitle}"
        return row.damage_text


class BundleTableModel(QAbstractTableModel):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.rows: tuple[BundleView, ...] = ()

    def set_rows(self, rows: tuple[BundleView, ...]) -> None:
        self.beginResetModel()
        self.rows = rows
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else 1

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid() or not (0 <= index.row() < len(self.rows)):
            return None
        bundle = self.rows[index.row()]
        if role == Qt.UserRole:
            return bundle
        if role == Qt.DisplayRole:
            return bundle.label
        if role == Qt.CheckStateRole:
            return Qt.Checked if bundle.selected else Qt.Unchecked
        return None


def opponent_headers(presentation: HelperPresentation) -> tuple[str, ...]:
    names = tuple(chip.title for chip in presentation.chips_them)
    return ("Move",) + (names or ("Opp. A", "Opp. B"))
