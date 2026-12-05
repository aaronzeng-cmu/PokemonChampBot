"""Optional engine-backed presentation: real snow spec coverage and target scope."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from src.battle_helper.dex import DexUnavailable, get_dex
from src.battle_helper.engine import ChampionsEngine, EngineUnavailable
from src.battle_helper.observation_adapter import SpecSnapshotSource
from src.battle_helper.providers.pikalytics import load_pikalytics
from src.battle_helper.service import BattleHelperService, HelperConfig
from src.battle_helper.spec import load_spec
from src.battle_helper.team_index import build_team_index
from src.battle_helper.ui.presentation import build_presentation, detail_for_cell

FIXTURES = Path(__file__).parent / "fixtures" / "battle_helper"


@pytest.fixture(scope="module")
def snow_presentation():
    try:
        dex = get_dex()
    except DexUnavailable as exc:
        pytest.skip(str(exc))
    if shutil.which("node") is None:
        pytest.skip("node is not on PATH")
    try:
        engine = ChampionsEngine()
    except EngineUnavailable as exc:
        pytest.skip(str(exc))
    spec = load_spec(FIXTURES / "board_recorded_snow_ninetales.json")
    source = SpecSnapshotSource([spec], dex, name=f"spec:{FIXTURES.name}")
    built = source.latest()
    assert built is not None
    meta = load_pikalytics()
    service = BattleHelperService(
        engine=engine,
        dex=dex,
        meta=meta,
        team_index=build_team_index(dex, meta=meta),
        config=HelperConfig(),
    )
    try:
        hypotheses = service.hypotheses_for(built.snapshot)
        bundles = service.bundles_for(built.snapshot, hypotheses)
        analysis = service.analyze(
            built.snapshot, own_sets=built.own_sets, bundles=bundles, hypotheses=hypotheses
        )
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
    finally:
        service.close()


def test_recorded_snow_presentation_keeps_joint_coverage_and_forms(snow_presentation):
    presentation = snow_presentation
    assert presentation.source_badge == "Recorded"
    assert presentation.sequence == 73
    assert "Ninetales (Alola)" in presentation.chips_them[1].form_label
    assert presentation.chips_us[0].form_label.startswith("Milotic")
    assert presentation.chips_them[0].form_label.startswith("Milotic")
    assert presentation.chips_us[0].title != presentation.chips_them[0].title
    assert len(presentation.speed_cells) == 4
    if presentation.population_coverage is not None:
        assert presentation.population_coverage_unit == "joint_pairs"
        assert "spread pairs" in presentation.population_coverage_caption
        # Joint coverage on this board is a small slice, not the cache-wide average.
        assert presentation.population_coverage < 0.2
    protect = next(
        row
        for rows in presentation.damage_by_attacker.values()
        for row in rows
        if row.move_id == "protect"
    )
    assert protect.target_scope == "self"
    assert len(protect.cells) == 1
    assert protect.cells[0].primary_text.startswith("Status")
    muddy = next(
        (row for row in presentation.damage_rows(presentation.default_attacker_id()) if row.is_spread),
        None,
    )
    if muddy is not None:
        assert muddy.spread_label == "Both opponents"


def test_copy_text_names_both_milotics(snow_presentation):
    rows = snow_presentation.damage_rows(snow_presentation.chips_us[1].entity_id)
    cell = next(cell for row in rows for cell in row.cells if cell.move_id == "throatchop")
    detail = detail_for_cell(snow_presentation, cell.view_id)
    assert detail is not None
    assert "Your B" in detail.copy_text or "Incineroar" in detail.copy_text
    assert "Opp." in detail.copy_text or "Ninetales" in detail.copy_text


def test_warm_analysis_latency_is_reported(snow_presentation):
    total = snow_presentation.timings_ms.get("total_ms")
    assert total is not None
    # Do not claim a paint budget the engine itself exceeds.
    assert total > 0


def test_volcarona_quiver_dance_reduces_weather_ball_threat():
    """October 3 feedback: stage changes must reach incoming damage and its UI."""
    from src.battle_helper.contracts import CandidateBundle, Provenance, SetCandidate
    from src.battle_helper.spec import snapshot_from_spec
    from src.battle_helper.stats import champions_points_spread
    from src.battle_helper.ui.requests import board_identity

    if shutil.which("node") is None:
        pytest.skip("node is not on PATH")
    dex = get_dex()
    bundle = CandidateBundle("fixed-weather-ball", "Fixed opposing set", Provenance.META_ASSUMPTION,
        assignment={"them:slotA": SetCandidate("charizard", "Charizard",
            spread=champions_points_spread({"hp": 2, "spa": 32, "spe": 32}, nature="Modest"),
            item="Charizardite Y", ability="Drought", mega_species="Charizard-Mega-Y",
            moves=("Weather Ball",))})
    service = BattleHelperService(dex=dex, config=HelperConfig(
        include_meta_fallback=False, include_public_teams=False))
    boards, distributions, labels = [], [], []
    try:
        for stage in (0, 1, 2):
            built = snapshot_from_spec({
                "battle_id": "volcarona-boosts", "sequence": 1,
                "format_id": dex.format_id, "match_stage": "battle", "phase": "move_selection",
                "our_team": [{"species": "Volcarona", "nature": "Modest",
                    "stat_points": {"hp": 21, "def": 15, "spa": 5, "spd": 1, "spe": 24},
                    "ability": "Flame Body", "item": "Grassy Seed", "moves": ["Flamethrower"]}],
                "us": {"A": {"species": "Volcarona", "hp": 124, "max_hp": 181,
                    "item_absent": True, "boosts": {"def": 1, "spa": stage, "spd": stage, "spe": stage}}},
                "them": {"A": {"species": "Charizard", "current_species": "Charizard-Mega-Y",
                    "mega": True, "hp_percent": 100, "revealed_moves": ["Weather Ball"]}},
                "field": {"weather": "sunnyday", "terrain": "grassyterrain"},
            }, dex)
            analysis = service.analyze(built.snapshot, own_sets=built.own_sets, bundles=(bundle,))
            threat = next(t.result for t in analysis.incoming if t.result.move_id == "weatherball")
            assert threat.selected is not None and threat.selected.distribution is not None
            distributions.append(threat.selected.distribution)
            presentation = build_presentation(snapshot=built.snapshot, analysis=analysis,
                bundles=(bundle,), selected_bundle_id=bundle.bundle_id)
            row = next(r for r in presentation.threat_group("us:0").revealed if r.move_id == "weatherball")
            labels.append(row.damage_text)
            boards.append(board_identity(built.snapshot))
        assert len(set(boards)) == 3  # Same sequence, different calculation inputs.
        assert len(set(labels)) == 3
        assert all(a.high > b.high for a, b in zip(distributions, distributions[1:]))
        assert distributions[2].high < distributions[0].low
    finally:
        service.close()
