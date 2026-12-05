#!/usr/bin/env python
"""Offscreen review images for the UI refresh, using the recorded snow board."""

from __future__ import annotations

import json
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import _path_setup  # noqa: F401
from PySide6.QtWidgets import QApplication

from capture_battle_helper_ui import _try_snow
from config.settings import ROOT_DIR
from src.battle_helper.ui.controller import HelperController
from src.battle_helper.ui.main_window import CompanionWindow
from src.battle_helper.ui.presentation import synthetic_assumed_mega, synthetic_trick_room
from src.battle_helper.ui.theme import apply_theme


def main() -> int:
    app = QApplication.instance() or QApplication([])
    apply_theme(app)
    controller = HelperController(start_worker=False)
    window = CompanionWindow(controller)
    frame = _try_snow(controller, window)
    if frame is None:
        window.close()
        return 1
    destination = ROOT_DIR / "docs/design/screenshots/review_20260924/refresh_after"
    destination.mkdir(parents=True, exist_ok=True)
    metrics = []
    for width in (420, 480, 560):
        window.resize(width, 860)
        window.show()
        for tab, name in ((0, "damage"), (2, "sets")):
            window._tabs_widget.setCurrentIndex(tab)
            window.apply_presentation(frame)
            app.processEvents()
            window._scroll.verticalScrollBar().setValue(0)
            app.processEvents()
            image = destination / f"{name}_{width}.png"
            window.grab().save(str(image), "PNG")
            metrics.append({"tab": name, "width": width,
                            "tab_height": window._tabs_widget.minimumHeight(),
                            "speed_height": window._speed_line.minimumHeight(),
                            "image": image.name})
    for name, frame in (("mega", synthetic_assumed_mega()),
                        ("trick_room", synthetic_trick_room())):
        window.resize(480, 860)
        window._tabs_widget.setCurrentIndex(0)
        window.apply_presentation(frame)
        app.processEvents()
        window._scroll.verticalScrollBar().setValue(0)
        app.processEvents()
        image = destination / f"{name}_480.png"
        window.grab().save(str(image), "PNG")
        metrics.append({"tab": name, "width": 480,
                        "tab_height": window._tabs_widget.minimumHeight(),
                        "speed_height": window._speed_line.minimumHeight(),
                        "image": image.name})
    (destination / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    window.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
