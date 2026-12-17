"""Central charcoal/navy tokens and the companion stylesheet."""

from __future__ import annotations

WINDOW = "#101521"
PANEL = "#192131"
RAISED = "#222D40"
TEXT = "#F1F5FB"
SECONDARY = "#B8C4D8"
LINE = "#354258"
ACCENT = "#B6A5FF"
OWN = "#91C9FF"
OPP = "#F3AEC8"
CAUTION = "#F2CA82"
GOOD = "#91DEB6"
SELECTED_FILL = "#29263E"

FONT_FAMILY = '"Segoe UI", "Yu Gothic UI", "Meiryo", "Malgun Gothic", "Microsoft JhengHei UI", "Microsoft YaHei UI", "Noto Sans CJK JP", "Noto Sans CJK KR", "Noto Sans CJK TC", "Noto Sans CJK SC", Arial, sans-serif'

STYLESHEET = f"""
QWidget {{
    background: {WINDOW};
    color: {TEXT};
    font-family: {FONT_FAMILY};
    font-size: 14px;
}}
QMainWindow, QDialog {{
    background: {WINDOW};
}}
QLabel {{
    background: transparent;
}}
QLabel#titleLabel {{
    font-size: 19px;
    font-weight: 600;
}}
QLabel#sectionLabel {{
    font-size: 13px;
    font-weight: 600;
}}
QLabel#metaLabel, QLabel#footerLabel {{
    font-size: 12px;
    color: {SECONDARY};
}}
QLabel#primaryNumber {{
    font-size: 18px;
    font-weight: 600;
}}
QLabel#chipTitle {{
    font-size: 13px;
    font-weight: 600;
}}
QLabel#ownLabel {{ color: {OWN}; }}
QLabel#oppLabel {{ color: {OPP}; }}
QLabel#cautionLabel {{ color: {CAUTION}; }}
QLabel#stagePreviewLabel {{
    color: {CAUTION};
    font-weight: 600;
}}
QLabel#stageBattleLabel {{
    color: {GOOD};
    font-weight: 600;
}}
QFrame#panel, QFrame#chip, QFrame#inspector, QFrame#overlayRoot, QFrame#pokeCard {{
    background: {PANEL};
    border: 1px solid {LINE};
    border-radius: 8px;
}}
QFrame#statCell {{
    background: {WINDOW};
    border-radius: 4px;
}}
QFrame#chipOwn {{ border-left: 2px solid {OWN}; background: {PANEL}; }}
QFrame#chipOpp {{ border-left: 2px solid {OPP}; background: {PANEL}; }}
QFrame#headerBar, QFrame#footerBar, QFrame#sourceBar {{
    background: {WINDOW};
    border: none;
}}
QPushButton {{
    min-height: 36px;
    padding: 6px 12px;
    border: 1px solid {LINE};
    border-radius: 6px;
    background: {PANEL};
    color: {TEXT};
}}
QPushButton:hover {{
    background: {RAISED};
}}
QPushButton:focus {{
    border: 2px solid {ACCENT};
}}
QPushButton:checked, QPushButton[selected="true"] {{
    background: {SELECTED_FILL};
    color: #E1D8FF;
    border: 1px solid {ACCENT};
}}
QPushButton#tabButton {{
    border: none;
    border-radius: 0;
    background: transparent;
    min-height: 36px;
}}
QPushButton#tabButton:checked {{
    color: {ACCENT};
    border-bottom: 2px solid {ACCENT};
    background: transparent;
}}
QPushButton#damageCell {{
    text-align: right;
    padding: 10px 6px;
    min-height: 92px;
    border: none;
    border-radius: 0;
    background: transparent;
}}
QPushButton#damageCell:checked {{
    background: {SELECTED_FILL};
    border-bottom: 2px solid {ACCENT};
}}
QTabWidget::pane {{
    border: none;
    background: {WINDOW};
}}
QTabBar::tab {{
    min-height: 36px;
    min-width: 72px;
    padding: 8px 12px;
    background: transparent;
    color: {SECONDARY};
    border: none;
    border-bottom: 2px solid transparent;
}}
QTabBar::tab:selected {{
    color: {ACCENT};
    border-bottom: 2px solid {ACCENT};
}}
QScrollArea {{
    border: none;
    background: {WINDOW};
}}
QSlider::groove:horizontal {{
    height: 4px;
    background: {LINE};
}}
QSlider::handle:horizontal {{
    width: 16px;
    height: 16px;
    margin: -6px 0;
    background: {ACCENT};
    border-radius: 8px;
}}
QMenu {{
    background: {PANEL};
    border: 1px solid {LINE};
}}
QMenu::item:selected {{
    background: {RAISED};
}}
QToolTip {{
    background: {RAISED};
    color: {TEXT};
    border: 1px solid {LINE};
}}
"""


def apply_theme(app) -> None:
    """Apply Fusion + the companion palette to a QApplication."""
    from pathlib import Path

    from PySide6.QtGui import QColor, QFont, QFontDatabase, QPalette
    from PySide6.QtWidgets import QApplication

    if not isinstance(app, QApplication):
        return
    app.setStyle("Fusion")
    family = "Segoe UI"
    for font_path in (
        Path(r"C:\Windows\Fonts\segoeui.ttf"),
        Path(r"C:\Windows\Fonts\arial.ttf"),
    ):
        if not font_path.is_file():
            continue
        font_id = QFontDatabase.addApplicationFont(str(font_path))
        families = QFontDatabase.applicationFontFamilies(font_id) if font_id != -1 else []
        if families:
            family = families[0]
            break
    language = app.property("helperLanguage")
    if language in {"zh-Hans", "zh-Hant", "ja", "ko"}:
        font_property = f"helperCjkFontFamily_{language}"
        cjk_family = app.property(font_property)
        if not cjk_family:
            # Offscreen Qt does not discover Windows fonts. Use the installed
            # CJK font for real UI and review captures without bundling a font.
            filenames = {
                "zh-Hans": ("msyh.ttc", "msjh.ttc", "simsun.ttc"),
                "zh-Hant": ("msjh.ttc", "msyh.ttc", "simsun.ttc"),
                "ja": ("YuGothR.ttc", "meiryo.ttc", "msgothic.ttc", "msyh.ttc"),
                "ko": ("malgun.ttf", "gulim.ttc", "msyh.ttc"),
            }[language]
            for filename in filenames:
                cjk_path = Path(r"C:\Windows\Fonts") / filename
                if cjk_path.is_file():
                    font_id = QFontDatabase.addApplicationFont(str(cjk_path))
                    families = QFontDatabase.applicationFontFamilies(font_id) if font_id != -1 else []
                    if families:
                        cjk_family = families[0]
                        app.setProperty(font_property, cjk_family)
                        break
        if cjk_family:
            family = cjk_family
    font = QFont(family)
    font.setStyleHint(QFont.SansSerif)
    font.setPixelSize(14)
    app.setFont(font)
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(WINDOW))
    palette.setColor(QPalette.WindowText, QColor(TEXT))
    palette.setColor(QPalette.Base, QColor(PANEL))
    palette.setColor(QPalette.AlternateBase, QColor(RAISED))
    palette.setColor(QPalette.Text, QColor(TEXT))
    palette.setColor(QPalette.Button, QColor(PANEL))
    palette.setColor(QPalette.ButtonText, QColor(TEXT))
    palette.setColor(QPalette.Highlight, QColor(ACCENT))
    palette.setColor(QPalette.HighlightedText, QColor(WINDOW))
    palette.setColor(QPalette.PlaceholderText, QColor(SECONDARY))
    palette.setColor(QPalette.ToolTipBase, QColor(RAISED))
    palette.setColor(QPalette.ToolTipText, QColor(TEXT))
    app.setPalette(palette)
    stylesheet = STYLESHEET
    if language in {"zh-Hans", "zh-Hant", "ja", "ko"}:
        stylesheet = stylesheet.replace(FONT_FAMILY, f'"{family}", {FONT_FAMILY}')
    app.setStyleSheet(stylesheet)
