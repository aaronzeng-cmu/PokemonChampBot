"""Windows attachment, DPI conversion, geometry persistence, protected regions."""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QRect, QSettings
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication, QWidget

SETTINGS_ORG = "PokemonChampBot"
SETTINGS_APP = "BattleHelper"

# Design annotations from the supplied 1920×1080 captures. Not controller coords.
PROTECTED_REGIONS: tuple[tuple[str, float, float, float, float], ...] = (
    ("opponent_hud", 0.55, 0.00, 0.45, 0.20),
    ("our_hud", 0.00, 0.79, 0.46, 0.21),
    ("right_commands", 0.70, 0.20, 0.30, 0.80),
    ("weather", 0.00, 0.00, 0.45, 0.15),
    ("left_log", 0.00, 0.27, 0.19, 0.10),
    ("move_info", 0.00, 0.15, 0.61, 0.64),
)


@dataclass(frozen=True)
class ForeignWindow:
    handle: int
    title: str
    process_id: int
    rect: QRect


def settings() -> QSettings:
    app = QApplication.instance()
    namespace = app.property("battleHelperSettingsApp") if app is not None else None
    return QSettings(SETTINGS_ORG, namespace or SETTINGS_APP)


def _has_real_window_system() -> bool:
    """Whether geometry belongs to a real desktop rather than a test backend.

    Repeatedly querying the offscreen platform's synthetic ``QScreen`` objects
    while short-lived top-level widgets are destroyed can corrupt the Windows
    Qt platform heap. Production uses the real ``windows`` plugin; tests and
    headless captures should not read or write persisted desktop geometry.
    """
    app = QGuiApplication.instance()
    if app is None:
        return False
    return app.platformName().strip().lower() not in {"offscreen", "minimal"}


def save_geometry(widget: QWidget, key: str) -> None:
    if not _has_real_window_system():
        return
    store = settings()
    store.setValue(f"geometry/{key}", widget.saveGeometry())


def restore_geometry(widget: QWidget, key: str) -> None:
    if not _has_real_window_system():
        return
    store = settings()
    blob = store.value(f"geometry/{key}")
    if blob:
        widget.restoreGeometry(blob)
    _clamp_to_screens(widget)


def _clamp_to_screens(widget: QWidget) -> None:
    app = QApplication.instance()
    if app is None:
        return
    geo = widget.frameGeometry()
    screens = app.screens()
    if not screens:
        return
    united = screens[0].availableGeometry()
    for screen in screens[1:]:
        united = united.united(screen.availableGeometry())
    if united.contains(geo.center()):
        return
    target = screens[0].availableGeometry()
    widget.move(
        max(target.left(), min(geo.x(), target.right() - geo.width())),
        max(target.top(), min(geo.y(), target.bottom() - geo.height())),
    )


def region_rect(content: QRect, name: str) -> QRect | None:
    for label, x, y, w, h in PROTECTED_REGIONS:
        if label == name:
            return QRect(
                content.x() + int(content.width() * x),
                content.y() + int(content.height() * y),
                int(content.width() * w),
                int(content.height() * h),
            )
    return None


def overlaps_protected(content: QRect, candidate: QRect, *, include_move_info: bool = False) -> tuple[str, ...]:
    hits: list[str] = []
    for name, x, y, w, h in PROTECTED_REGIONS:
        if name == "move_info" and not include_move_info:
            continue
        rect = QRect(
            content.x() + int(content.width() * x),
            content.y() + int(content.height() * y),
            int(content.width() * w),
            int(content.height() * h),
        )
        if rect.intersects(candidate):
            hits.append(name)
    return tuple(hits)


class WindowAnchor:
    """Remember a foreign window by process/handle. Never move the emulator."""

    def __init__(self) -> None:
        self.current: ForeignWindow | None = None

    def list_windows(self) -> tuple[ForeignWindow, ...]:
        return tuple(_enumerate_windows())

    def remember(self, window: ForeignWindow) -> None:
        self.current = window
        store = settings()
        store.setValue("anchor/handle", window.handle)
        store.setValue("anchor/pid", window.process_id)
        store.setValue("anchor/title", window.title)

    def refresh(self) -> ForeignWindow | None:
        if self.current is None:
            return None
        for window in _enumerate_windows():
            if window.handle == self.current.handle and window.process_id == self.current.process_id:
                self.current = window
                return window
        self.current = None
        return None

    def suggest_companion_geometry(self, window: ForeignWindow, *, width: int = 480, height: int = 860) -> QRect | None:
        app = QApplication.instance()
        if app is None:
            return None
        screen = app.screenAt(window.rect.center()) or app.primaryScreen()
        available = screen.availableGeometry()
        x = window.rect.right() + 12
        y = window.rect.top()
        if x + width > available.right():
            x = window.rect.left() - width - 12
        if x < available.left():
            x = available.left()
        y = max(available.top(), min(y, available.bottom() - height))
        return QRect(x, y, width, height)

    def suggest_compact_exterior(self, window: ForeignWindow, *, width: int = 384, height: int = 220) -> QRect:
        rect = QRect(window.rect.right() + 12, window.rect.top() + 48, width, height)
        return rect


def _enumerate_windows() -> list[ForeignWindow]:
    try:
        import ctypes
        from ctypes import wintypes
    except Exception:
        return []

    user32 = ctypes.windll.user32
    results: list[ForeignWindow] = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def callback(hwnd, _lparam):
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buffer = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buffer, length + 1)
        title = buffer.value.strip()
        if not title:
            return True
        pid = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        rect = wintypes.RECT()
        user32.GetWindowRect(hwnd, ctypes.byref(rect))
        results.append(
            ForeignWindow(
                handle=int(hwnd),
                title=title,
                process_id=int(pid.value),
                rect=QRect(rect.left, rect.top, rect.right - rect.left, rect.bottom - rect.top),
            )
        )
        return True

    user32.EnumWindows(callback, 0)
    return results
