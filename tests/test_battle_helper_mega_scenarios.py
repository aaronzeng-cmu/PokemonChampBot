"""Mega choices are explicit scenarios and never overwrite observed state."""

from __future__ import annotations

import shutil
from dataclasses import replace

import pytest

from config.regulation import REGULATION
from src.battle_helper.contracts import CandidateBundle, Provenance, SetCandidate, observed, unknown_fact
from src.battle_helper.dex import DexUnavailable, get_dex
from src.battle_helper.engine import ChampionsEngine, EngineUnavailable
from src.battle_helper.engine.context import ContextBuilder
from src.battle_helper.mega_scenarios import (
    apply_mega_choices, available_mega_choices, calculate_mega_speed_variants,
    selected_mega_choices,
)
from src.battle_helper.service import BattleHelperService, HelperConfig
from src.battle_helper.spec import snapshot_from_spec
from src.battle_helper.observation_adapter import SourceHealth
from src.battle_helper.ui.requests import AnalysisRequest
from src.battle_helper.ui.worker import AnalysisWorker


def _board():
    try:
        dex = get_dex(format_id=REGULATION.doubles_format)
    except DexUnavailable as exc:
        pytest.skip(str(exc))
    spec = {
        "battle_id": "mega_scenario_check", "format_id": dex.format_id,
        "sequence": 1, "turn": 1, "phase": "turn_decision",
        "our_team": [{
            "species": "Metagross", "nature": "Jolly", "item": "Metagrossite",
            "ability": "Clear Body", "stat_points": {"hp": 6, "atk": 28, "spe": 32},
            "moves": ["Meteor Mash", "Zen Headbutt", "Earthquake", "Protect"],
        }],
        "us": {"A": {"species": "Metagross", "hp": 160, "max_hp": 160}},
        "them": {"A": {"species": "Charizard", "hp_percent": 100,
                          "revealed_moves": ["Flamethrower"]}},
    }
    return dex, snapshot_from_spec(spec, dex)


def test_available_forms_include_own_stone_and_both_opposing_charizard_megas():
    dex, built = _board()
    snapshot = built.snapshot
    options = available_mega_choices(snapshot, dex, built.own_sets)
    ours = snapshot.active("us", "A")
    theirs = snapshot.active("them", "A")
    assert ours is not None and theirs is not None
    assert [entry.choice_id for entry in options[ours.entity_id]] == ["base", "metagrossmega"]
    assert [entry.choice_id for entry in options[theirs.entity_id]] == [
        "base", "charizardmegax", "charizardmegay",
    ]
    assert selected_mega_choices(options, {theirs.entity_id: "invalid"})[theirs.entity_id] == "base"
    used = replace(snapshot, mons={
        **snapshot.mons,
        ours.entity_id: replace(ours, mega_evolved=observed(True, field_name="mega_evolved")),
    })
    assert ours.entity_id not in available_mega_choices(used, dex, built.own_sets)
    remembered = replace(snapshot, mega_used_sides=("them",))
    assert theirs.entity_id not in available_mega_choices(remembered, dex, built.own_sets)


@pytest.mark.parametrize("format_id", (REGULATION.singles_format, REGULATION.doubles_format))
def test_mega_stones_require_exact_eligible_form(format_id):
    try:
        dex = get_dex(format_id=format_id)
    except DexUnavailable as exc:
        pytest.skip(str(exc))
    assert dex.mega_species_for("Raichu", "Raichunite X") == "Raichu-Mega-X"
    assert dex.mega_stones_for("Raichu") == ("Raichunite X", "Raichunite Y")
    assert dex.mega_species_for("Raichu-Alola", "Raichunite X") is None
    assert dex.mega_stones_for("Raichu-Alola") == ()
    assert dex.mega_species_for("Slowbro-Galar", "Slowbronite") is None
    assert dex.mega_stones_for("Slowbro-Galar") == ()


def test_regional_raichu_has_no_mega_scenario_even_with_base_species_or_stone():
    dex, built = _board()
    snapshot = built.snapshot
    ours = snapshot.active("us", "A")
    theirs = snapshot.active("them", "A")
    assert ours is not None and theirs is not None
    alolan_ours = replace(
        ours,
        species=observed("Raichu-Alola", field_name="species"),
        base_species=observed("Raichu", field_name="base_species"),
        item=observed("Raichunite X", field_name="item"),
    )
    alolan_theirs = replace(
        theirs,
        species=observed("Raichu-Alola", field_name="species"),
        base_species=observed("Raichu", field_name="base_species"),
        mega_evolved=unknown_fact(field_name="mega_evolved"),
    )
    regional = replace(snapshot, mons={
        **snapshot.mons,
        ours.entity_id: alolan_ours,
        theirs.entity_id: alolan_theirs,
    })
    options = available_mega_choices(regional, dex, built.own_sets)
    assert ours.entity_id not in options
    assert theirs.entity_id not in options

    stale_candidate = SetCandidate(
        candidate_id="old_base_form_set", species="Raichu",
        item="Raichunite X", mega_species="Raichu-Mega-X",
    )
    regional_context, _ = ContextBuilder(dex).entity_for_candidate(alolan_theirs, stale_candidate)
    assert not regional_context.mega
    assert regional_context.current_species == "Raichu-Alola"

    regular = replace(regional, mons={
        **regional.mons,
        theirs.entity_id: replace(alolan_theirs, species=observed("Raichu", field_name="species")),
    })
    assert {entry.choice_id for entry in available_mega_choices(regular, dex, built.own_sets)[theirs.entity_id]} == {
        "base", "raichumegax", "raichumegay",
    }
    regular_context, _ = ContextBuilder(dex).entity_for_candidate(
        regular.mons[theirs.entity_id], stale_candidate,
    )
    assert regular_context.mega
    assert regular_context.current_species == "Raichu-Mega-X"


def test_observed_mega_form_wins_over_old_candidate_form():
    dex, built = _board()
    theirs = built.snapshot.active("them", "A")
    assert theirs is not None
    observed_y = replace(theirs,
        species=observed("Charizard-Mega-Y", field_name="species"),
        mega_evolved=observed(True, field_name="mega_evolved"),
        item=observed("Charizardite Y", field_name="item"),
    )
    candidate_x = SetCandidate(candidate_id="x", species="Charizard",
                               item="Charizardite X", mega_species="Charizard-Mega-X")
    entity, _assumptions = ContextBuilder(dex).entity_for_candidate(observed_y, candidate_x)
    assert entity.current_species == "Charizard-Mega-Y"
    assert entity.ability == "Drought"


def test_mega_scenarios_change_engine_speed_and_damage_without_changing_board():
    if shutil.which("node") is None:
        pytest.skip("Node is unavailable")
    dex, built = _board()
    snapshot = built.snapshot
    ours = snapshot.active("us", "A")
    theirs = snapshot.active("them", "A")
    assert ours is not None and theirs is not None
    options = available_mega_choices(snapshot, dex, built.own_sets)
    bundle = CandidateBundle(
        bundle_id="charizard", label="Charizard candidate",
        provenance=Provenance.META_ASSUMPTION,
        assignment={theirs.entity_id: SetCandidate(
            candidate_id="charizard", species="Charizard", moves=("Flamethrower",),
        )},
    )
    base_choices = selected_mega_choices(options, {})
    base_snapshot, base_bundles = apply_mega_choices(snapshot, (bundle,), options, base_choices)
    mega_choices = {**base_choices, ours.entity_id: "metagrossmega", theirs.entity_id: "charizardmegax"}
    mega_snapshot, mega_bundles = apply_mega_choices(snapshot, (bundle,), options, mega_choices)
    assert snapshot.mons[ours.entity_id].mega_evolved.value is False
    assert mega_snapshot.mons[ours.entity_id].mega_evolved.value is True
    assert mega_bundles[0].assignment[theirs.entity_id].mega_species == "Charizard-Mega-X"

    try:
        engine = ChampionsEngine(format_id=dex.format_id)
    except EngineUnavailable as exc:
        pytest.skip(str(exc))
    try:
        with BattleHelperService(engine=engine, dex=dex, config=HelperConfig(
            include_meta_fallback=False, include_public_teams=False,
        )) as service:
            base = service.analyze(base_snapshot, own_sets=built.own_sets, bundles=base_bundles)
            mega = service.analyze(mega_snapshot, own_sets=built.own_sets, bundles=mega_bundles)
            base_speed = {row.entity_id: row.bounds for row in base.speed.profiles}
            mega_speed = {row.entity_id: row.bounds for row in mega.speed.profiles}
            assert base_speed[ours.entity_id] != mega_speed[ours.entity_id]
            assert base.outgoing and mega.outgoing and base.incoming and mega.incoming
            base_ground = next(row for row in base.outgoing if row.move_id == "earthquake")
            mega_ground = next(row for row in mega.outgoing if row.move_id == "earthquake")
            assert base_ground.feasibility.immune
            assert not mega_ground.feasibility.immune
            base_threat = base.incoming[0].result.selected
            mega_threat = mega.incoming[0].result.selected
            assert base_threat is not None and mega_threat is not None
            assert base_threat.distribution is not None and mega_threat.distribution is not None
            assert base_threat.distribution.percent_range != mega_threat.distribution.percent_range
            variants = calculate_mega_speed_variants(
                service, snapshot, bundle, built.own_sets, options, base_choices,
            )
            labels = {row.choice_id for row in variants}
            assert {"metagrossmega", "charizardmegax", "charizardmegay"} <= labels
    finally:
        engine.close()


def test_worker_exposes_mega_selector_and_dashed_speed_alternatives():
    if shutil.which("node") is None:
        pytest.skip("Node is unavailable")
    dex, built = _board()
    try:
        engine = ChampionsEngine(format_id=dex.format_id)
    except EngineUnavailable as exc:
        pytest.skip(str(exc))
    try:
        with BattleHelperService(engine=engine, dex=dex, config=HelperConfig(
            include_meta_fallback=False, include_public_teams=False,
        )) as service:
            worker = AnalysisWorker()
            worker._service = service
            request = AnalysisRequest(
                revision=1, source_generation=1, snapshot=built.snapshot,
                own_sets=built.own_sets, source_health=SourceHealth(source="spec", connected=True),
                source_kind="recorded", source_name="spec:mega_check",
            )
            base = worker._analyze(request)
            theirs = built.snapshot.active("them", "A")
            assert theirs is not None
            assert base.analysis is not None
            assert {entry.choice_id for entry in base.mega_options[theirs.entity_id]} == {
                "base", "charizardmegax", "charizardmegay",
            }
            ghosts = [value for value in base.speed_values if value.potential_mega]
            assert {value.species for value in ghosts} >= {"Charizard-Mega-X", "Charizard-Mega-Y"}
            mega = worker._analyze(replace(request, revision=2, mega_choices={
                theirs.entity_id: "charizardmegax",
            }))
            assert mega.analysis is not None
            assert mega.mega_selected[theirs.entity_id] == "charizardmegax"
            assert any(value.entity_id == theirs.entity_id and value.species == "Charizard-Mega-X"
                       for value in mega.speed_values)
            assert any(value.potential_mega and value.species == "Charizard"
                       for value in mega.speed_values)
    finally:
        engine.close()
