#!/usr/bin/env python
"""Offline receipt-detail QA using real worker results and the existing UI grabber.

Outputs disposable screenshots under tmp by default. Never starts a reader,
connects to an emulator, or enables replay receipt recording.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path

import _path_setup  # noqa: F401

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import QApplication

import capture_battle_helper_ui as capture
from config.regulation import REGULATION
from src.battle_helper.dex import get_dex
from src.battle_helper.spec import load_spec, snapshot_from_spec
from src.battle_helper.ui.controller import HelperController
from src.battle_helper.ui.localization import install_localization, translate_tree
from src.battle_helper.ui.main_window import CompanionWindow
from src.battle_helper.ui.overlay import CompactOverlay
from src.battle_helper.ui.requests import AnalysisRequest
from src.battle_helper.ui.theme import apply_theme
from src.battle_helper.ui.worker import AnalysisWorker


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("tmp/showdex-phase1-ui"))
    parser.add_argument("--compare-hits", action="store_true", help="Capture both normal and critical inspector modes")
    args = parser.parse_args()
    capture.OUT = args.out.resolve()
    app = QApplication.instance() or QApplication([])
    # Qt's offscreen plugin may not discover Windows system fonts on its own.
    for filename in ("segoeui.ttf", "meiryo.ttc", "msyh.ttc"):
        font = Path("C:/Windows/Fonts") / filename
        if font.is_file():
            QFontDatabase.addApplicationFont(str(font))
    apply_theme(app)
    snow = load_spec("tests/fixtures/battle_helper/board_recorded_snow_ninetales.json")
    captures = []
    for mode, format_id in (("doubles", REGULATION.doubles_format), ("singles", REGULATION.singles_format)):
        spec = copy.deepcopy(snow)
        spec["format_id"] = format_id
        if mode == "singles":
            spec["us"].pop("B", None)
            spec["them"].pop("B", None)
            # Explicit synthetic revealed attack: this fixture has no Singles metadata.
            spec["them"]["A"]["revealed_moves"] = ["Ice Beam"]
        built = snapshot_from_spec(spec, get_dex(format_id=format_id))
        worker = AnalysisWorker(format_id=format_id)
        worker.initialize()
        controller = HelperController(start_worker=False, metadata_offline=True)
        window = CompanionWindow(controller)
        try:
            view = worker._analyze(AnalysisRequest(1, 1, built.snapshot, own_sets=built.own_sets, source_kind="recorded"))
            assert view.receipt and not view.advice_blocked and not view.engine_error
            controller._swap(view)
            window.resize(420, 860)
            window.show()
            for language in ("en", "de", "ja", "zh-Hans"):
                install_localization(app, language)
                for incoming in (False, True):
                    window._tabs_widget.setCurrentIndex(1 if incoming else 0)
                    if incoming:
                        identity = next(iter(window._threat_row_widgets))
                    else:
                        identity = next(cell.view_id for row in view.damage_rows(view.default_attacker_id())
                                        for cell in row.cells if cell.has_numeric_damage)
                    window._inspect_cell(identity)
                    for hit_index in ((0, 1) if args.compare_hits else (0,)):
                        window._detail_hit_mode.setCurrentIndex(hit_index)
                        translate_tree(window)
                        app.processEvents()
                        window._scroll.ensureWidgetVisible(window._inspector_frame)
                        app.processEvents()
                        suffix = ("_critical" if hit_index else "_normal") if args.compare_hits else ""
                        stem = f"{mode}_{language}_{'incoming' if incoming else 'outgoing'}{suffix}"
                        capture._grab(window, stem + ".png")
                        capture._grab(window._inspector_frame, stem + "_detail.png")
                        captures.append({"file": stem + ".png", "width": window.width(),
                                         "detail_width": window._inspector_frame.width(), "receipt_id": view.receipt.receipt_id})
            install_localization(app, "en")
            overlay = CompactOverlay()
            overlay.apply_presentation(view, identity)
            overlay.resize(400, 400)
            capture._grab(overlay, f"{mode}_overlay.png")
            overlay.close()
        finally:
            window.close()
            worker.shutdown()
    (capture.OUT / "summary.json").write_text(json.dumps(captures, indent=2), encoding="utf-8")
    print(f"Captured {len(captures)} companion/detail pairs and two overlays in {capture.OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
