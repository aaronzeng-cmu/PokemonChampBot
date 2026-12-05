#!/usr/bin/env python
"""Grab offscreen native companion screenshots for the UI handoff.

Uses a labeled synthetic layout when the engine is unavailable. When Node and
the pinned Showdown checkout are present, also captures the recorded snow spec.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import _path_setup  # noqa: F401

os.environ.setdefault("QT_QPA_PLATFORM", "windows")

from PySide6.QtWidgets import QApplication

from src.battle_helper.ui.controller import HelperController
from src.battle_helper.ui.main_window import CompanionWindow
from src.battle_helper.ui.overlay import CompactOverlay
from src.battle_helper.ui.presentation import (
    HelperPresentation,
    synthetic_engine_failure,
    synthetic_recorded_layout,
    synthetic_stale_live,
    synthetic_trick_room,
    synthetic_unknown_speed,
)
from src.battle_helper.ui.theme import apply_theme
from config.settings import ROOT_DIR

OUT = ROOT_DIR / "docs" / "design" / "screenshots"


def _grab(window, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    window.show()
    window.raise_()
    app = QApplication.instance()
    if app is not None:
        app.processEvents()
    pixmap = window.grab()
    path = OUT / name
    pixmap.save(str(path), "PNG")


def _try_snow(controller, window) -> HelperPresentation | None:
    spec = ROOT_DIR / "tests/fixtures/battle_helper/board_recorded_snow_ninetales.json"
    if shutil.which("node") is None or not spec.is_file():
        return None
    try:
        from src.battle_helper.dex import get_dex
        from src.battle_helper.engine import ChampionsEngine
        from src.battle_helper.observation_adapter import SpecSnapshotSource
        from src.battle_helper.service import BattleHelperService
        from src.battle_helper.spec import load_spec
        from src.battle_helper.ui.presentation import build_presentation

        dex = get_dex()
        source = SpecSnapshotSource([load_spec(spec)], dex, name="spec:board_recorded_snow_ninetales.json")
        built = source.latest()
        if built is None:
            return None
        with BattleHelperService(engine=ChampionsEngine(), dex=dex) as service:
            hypotheses = service.hypotheses_for(built.snapshot)
            bundles = service.bundles_for(built.snapshot, hypotheses)
            analysis = service.analyze(built.snapshot, own_sets=built.own_sets, bundles=bundles, hypotheses=hypotheses)
            return build_presentation(
                snapshot=built.snapshot,
                analysis=analysis,
                bundles=bundles,
                hypotheses=hypotheses,
                selected_bundle_id=bundles[0].bundle_id if bundles else "",
                source_health=source.health(),
                source_kind="recorded",
                source_name="spec:board_recorded_snow_ninetales.json",
            )
    except Exception as exc:
        print(f"snow capture skipped: {exc}", file=sys.stderr)
        return None


def main() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    apply_theme(app)
    controller = HelperController(start_worker=False)
    window = CompanionWindow(controller)
    window.resize(480, 860)
    summary = {"captures": [], "notes": []}

    layout = synthetic_recorded_layout()
    window.apply_presentation(layout)
    app.processEvents()
    _grab(window, "companion_synthetic_layout.png")
    summary["captures"].append({"file": "companion_synthetic_layout.png", "synthetic": True, "size": [480, 860]})

    window.resize(420, 620)
    app.processEvents()
    _grab(window, "companion_synthetic_min_width.png")
    summary["captures"].append({"file": "companion_synthetic_min_width.png", "synthetic": True, "size": [420, 620]})

    window.resize(480, 860)
    window.apply_presentation(synthetic_stale_live())
    app.processEvents()
    _grab(window, "companion_synthetic_stale.png")
    summary["captures"].append({"file": "companion_synthetic_stale.png", "synthetic": True, "state": "stale live fixture"})
    window.apply_presentation(synthetic_engine_failure())
    app.processEvents()
    _grab(window, "companion_synthetic_engine_failure.png")
    summary["captures"].append({"file": "companion_synthetic_engine_failure.png", "synthetic": True, "state": "engine unavailable"})

    overlay = CompactOverlay()
    overlay.apply_presentation(layout, "")
    overlay.resize(400, 400)
    app.processEvents()
    _grab(overlay, "compact_synthetic.png")
    summary["captures"].append({"file": "compact_synthetic.png", "synthetic": True, "size": [400, 400]})
    overlay.close()

    window.apply_presentation(synthetic_trick_room())
    app.processEvents()
    _grab(window, "companion_synthetic_trick_room.png")
    summary["captures"].append({"file": "companion_synthetic_trick_room.png", "synthetic": True, "note": "Trick Room caption; numeric axis still slower-left"})

    window.apply_presentation(synthetic_unknown_speed())
    app.processEvents()
    _grab(window, "companion_synthetic_unknown_speed.png")
    summary["captures"].append({"file": "companion_synthetic_unknown_speed.png", "synthetic": True, "note": "Unknown Speed grouped off-axis"})

    window.apply_presentation(layout)
    if window._reference_host is not None:
        window._reference_host.pin("them:0", window._opp_a)
        app.processEvents()
        _grab(window._reference_host.card, "companion_reference_card.png")
        summary["captures"].append({"file": "companion_reference_card.png", "synthetic": True, "note": "Pinned opposing Milotic reference card"})
        window._reference_host.dismiss()

    snow = _try_snow(controller, window)
    if snow is not None:
        window.apply_presentation(snow)
        attacker = snow.chips_us[-1].entity_id if snow.chips_us else ""
        if attacker:
            window.controller.select_attacker(attacker)
            window.apply_presentation(snow)
            window._choose_attacker(attacker)
        throat = next(
            (cell for row in snow.damage_rows(attacker) for cell in row.cells if cell.move_id == "throatchop" and "them:1" in cell.target_id),
            None,
        )
        if throat is None:
            throat = next((cell for row in snow.damage_rows(attacker) for cell in row.cells if cell.move_id == "throatchop"), None)
        if throat is not None:
            window._inspect_cell(throat.view_id)
        app.processEvents()
        _grab(window, "companion_recorded_snow.png")
        summary["captures"].append(
            {
                "file": "companion_recorded_snow.png",
                "synthetic": False,
                "sequence": snow.sequence,
                "coverage": snow.population_coverage,
                "coverage_caption": snow.population_coverage_caption,
                "timings_ms": dict(snow.timings_ms),
            }
        )
        window._tabs_widget.setCurrentIndex(1)
        app.processEvents()
        _grab(window, "companion_recorded_snow_threats.png")
        window._tabs_widget.setCurrentIndex(2)
        app.processEvents()
        _grab(window, "companion_recorded_snow_sets.png")
        overlay = CompactOverlay()
        overlay.apply_presentation(snow, throat.view_id if throat else "")
        overlay.resize(400, 400)
        app.processEvents()
        _grab(overlay, "compact_recorded_snow.png")
        summary["captures"].append({"file": "compact_recorded_snow.png", "synthetic": False, "size": [400, 400]})
        overlay.close()
        summary["notes"].append("Recorded snow board is sequence 73; not frames 141/200.")
    else:
        summary["notes"].append("Engine unavailable; recorded snow screenshots not captured.")

    summary["title"] = "Battle helper native UI captures"
    summary["captured_at"] = "2026-09-18"
    summary["default_size"] = [480, 860]
    summary["minimum_size"] = [420, 620]
    summary["compact_size"] = [400, 400]
    summary["notes"].append("Synthetic captures are layout fixtures, not reviewed damage.")
    summary["notes"].append("Speed line uses Pokémon icons, team outlines, and collision lanes; hover cards are local dex data.")
    summary["not_verified_manually"] = [
        "overlay click-through over a running emulator",
        "layout mode drag on a physical desktop",
        "125% and 150% DPI across monitors",
        "protected-region hide when Move Info is open",
    ]
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    window.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
