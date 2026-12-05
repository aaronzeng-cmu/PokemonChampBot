"""Translate Qt display properties while retaining their English source text.

No presentation IDs, combo item data, editable contents or engine inputs are
translated. Source strings on each Qt object permit switching back to English,
including existing dialogs, reference cards and the compact overlay.
"""
from __future__ import annotations

from functools import lru_cache
import json
import re
from string import Formatter

from PySide6.QtCore import QEvent, QObject, QTimer
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (QAbstractButton, QApplication, QComboBox, QLabel,
                               QLineEdit, QPlainTextEdit, QTabWidget, QTextEdit, QWidget)

from ..localization import RESOURCE_DIR, localize_names, validate_language

_language = "en"


@lru_cache(maxsize=16)
def catalog(language: str = "zh-Hans") -> dict[str, str]:
    validate_language(language)
    if language == "en":
        return {}
    filename = f"ui_{language.replace('-', '_')}.json"
    return json.loads((RESOURCE_DIR / filename).read_text(encoding="utf-8"))


@lru_cache(maxsize=16)
def _templates(language: str):
    result = []
    for source, translated in catalog(language).items():
        parts = list(Formatter().parse(source))
        if not any(field is not None for _, field, _, _ in parts):
            continue
        pattern, fields = "", []
        for literal, field, _, _ in parts:
            pattern += re.escape(literal)
            if field is not None:
                pattern += "([^·\n]+?)"
                fields.append(field)
        result.append((re.compile(pattern, re.DOTALL), fields, translated))
    return sorted(result, key=lambda entry: len(entry[0].pattern), reverse=True)


@lru_cache(maxsize=8192)
def tr(text: str) -> str:
    if _language == "en" or not text:
        return text
    exact = catalog(_language).get(text)
    if exact is not None and "{" not in text:
        return exact
    if re.search(r"</?(?:b|br|span|a)\b", text):
        return "".join(part if part.startswith("<") else tr(part)
                       for part in re.split(r"(<[^>]*>)", text))
    for pattern, fields, translated in _templates(_language):
        match = pattern.fullmatch(text)
        if match:
            values = {key: tr(value)
                      for key, value in zip(fields, match.groups())}
            return translated.format(**values)
    if "\n" in text:
        return "\n".join(tr(part) for part in text.split("\n"))
    if " · " in text:
        for match in reversed(list(re.finditer(" · ", text))):
            prefix = text[:match.start()]
            if prefix in catalog(_language):
                return tr(prefix) + " · " + tr(text[match.end():])
        return " · ".join(tr(part) for part in text.split(" · "))
    stripped = text.strip()
    if stripped and stripped != text:
        start = len(text) - len(text.lstrip())
        end = len(text.rstrip())
        return text[:start] + tr(stripped) + text[end:]
    hp = re.fullmatch(r"(\d+ / \d+) HP", text)
    if hp:
        return hp[1] + " " + catalog(_language).get("HP", "HP")
    return localize_names(text, _language)


def _property(obj, key, getter, setter) -> None:
    current = getter()
    source_key, output_key = f"helperI18n_{key}_source", f"helperI18n_{key}_output"
    source = obj.property(source_key) if current == obj.property(output_key) else current
    if not isinstance(source, str):
        source = current
    output = tr(source)
    obj.setProperty(source_key, source)
    obj.setProperty(output_key, output)
    if current != output:
        setter(output)


def translate_tree(root: QObject) -> None:
    """Display-only bindings; never touch objectName, action data or input text."""
    for obj in [root, *root.findChildren(QObject)]:
        if isinstance(obj, (QLabel, QAbstractButton, QAction)):
            _property(obj, "text", obj.text, obj.setText)
        if isinstance(obj, QWidget):
            for name in ("windowTitle", "toolTip", "statusTip", "accessibleName", "accessibleDescription"):
                setter = "set" + name[0].upper() + name[1:]
                _property(obj, name, getattr(obj, name), getattr(obj, setter))
        if isinstance(obj, QAction):
            _property(obj, "toolTip", obj.toolTip, obj.setToolTip)
            _property(obj, "statusTip", obj.statusTip, obj.setStatusTip)
        if isinstance(obj, QTabWidget):
            for index in range(obj.count()):
                _property(obj, f"tab_{index}", lambda i=index: obj.tabText(i),
                          lambda value, i=index: obj.setTabText(i, value))
        if isinstance(obj, QComboBox):
            for index in range(obj.count()):
                _property(obj, f"item_{index}", lambda i=index: obj.itemText(i),
                          lambda value, i=index: obj.setItemText(i, value))
        if isinstance(obj, (QLineEdit, QPlainTextEdit, QTextEdit)):
            _property(obj, "placeholder", obj.placeholderText, obj.setPlaceholderText)


class TranslationManager(QObject):
    def __init__(self, app):
        super().__init__(app)
        self.app = app
        self.pending = False
        app.installEventFilter(self)

    def eventFilter(self, obj, event):  # noqa: N802 - Qt API
        if (isinstance(obj, QWidget) and obj.isWindow()
                and event.type() in (QEvent.Show, QEvent.LayoutRequest)):
            if event.type() == QEvent.Show:
                translate_tree(obj)
            elif not self.pending:
                self.pending = True
                QTimer.singleShot(0, self.refresh)
        return False

    def refresh(self):
        self.pending = False
        for widget in self.app.topLevelWidgets():
            translate_tree(widget)


def install_localization(app: QApplication, language: str) -> TranslationManager:
    global _language
    _language = validate_language(language)
    tr.cache_clear()
    app.setProperty("helperLanguage", language)
    manager = getattr(app, "helper_translation_manager", None)
    if manager is None:
        manager = TranslationManager(app)
        app.helper_translation_manager = manager
    manager.refresh()
    return manager
