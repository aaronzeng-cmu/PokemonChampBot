"""Replacement previews preserve observations and calculate the selected bench."""
from dataclasses import replace

import pytest

from config.regulation import REGULATION
from src.battle_helper.contracts import Phase, Coverage
from src.battle_helper.dex import get_dex
from src.battle_helper.observation_adapter import SourceHealth
from src.battle_helper.spec import snapshot_from_spec
from src.battle_helper.switch_preview import (
    available_switch_options, selected_switch_choices, apply_switch_choices,
)
from src.battle_helper.ui.presentation import build_presentation


def replacement_board(format_id=None):
    dex = get_dex(format_id=format_id or REGULATION.doubles_format)
    spec = {
        "battle_id": "replacement", "session_id": "replacement-session", "sequence": 10,
        "format_id": dex.format_id, "phase": "force_switch", "match_stage": "battle",
        "our_team": [
            {"species": "Metagross", "nature": "Adamant", "stat_points": {"hp": 24, "atk": 15, "spe": 27},
             "moves": ["Iron Head"], "ability": "Clear Body", "item": "Metagrossite"},
            {"species": "Garchomp", "nature": "Jolly", "stat_points": {"hp": 8, "atk": 26, "spe": 32},
             "moves": ["Dragon Claw", "Earthquake"], "ability": "Rough Skin", "item": "Life Orb"},
            {"species": "Rillaboom", "nature": "Adamant", "stat_points": {"hp": 32, "atk": 32},
             "moves": ["Wood Hammer"], "ability": "Grassy Surge", "item": "Miracle Seed"},
            {"species": "Incineroar", "nature": "Careful", "stat_points": {"hp": 32, "spd": 32},
             "moves": ["Flare Blitz"], "ability": "Intimidate", "item": "Sitrus Berry"},
        ],
        "us": {"A": {"species": "Metagross", "hp": 0, "max_hp": 179, "fainted": True}},
        "us_bench": {"Garchomp": {"hp": 170, "max_hp": 191, "status": "par", "boosts": {"atk": 3}}},
        "them": {"A": {"species": "Charizard", "hp_percent": 100, "revealed_moves": ["Flamethrower"]}},
        "fainted_species": {"us": ["Metagross"]},
        "field": {"terrain": "psychicterrain", "us_side": {"tailwind": 2}},
    }
    if dex.format_id == REGULATION.doubles_format:
        spec["us"]["B"] = {"species": "Incineroar", "hp": 202, "max_hp": 202}
    return dex, snapshot_from_spec(spec, dex)


@pytest.mark.parametrize("format_id", [REGULATION.singles_format, REGULATION.doubles_format])
def test_replacement_filters_active_and_fainted_and_preserves_source(format_id):
    _, built = replacement_board(format_id)
    original = built.snapshot
    options = available_switch_options(original)
    assert set(options) == {"A"}
    expected = {"Garchomp", "Rillaboom"} if format_id == REGULATION.doubles_format else {"Garchomp", "Rillaboom", "Incineroar"}
    assert {option.label for option in options["A"]} == expected
    preview = apply_switch_choices(original, {"A": "us:1"})
    assert preview.active("us", "A").species.value == "Garchomp"
    assert preview.active("us", "A").hp == original.mons["us:1"].hp
    assert preview.active("us", "A").status.value == "par"
    assert preview.active("us", "A").boosts.value == {}
    assert preview.field_conditions == original.field_conditions
    assert original.active("us", "A").species.value == "Metagross"
    assert original.mons["us:1"].slot is None
    assert original.mons["us:1"].boosts.value == {"atk": 3}
    assert preview.context_fingerprint() != original.context_fingerprint()
    assert apply_switch_choices(original, {}) is original


def test_double_replacement_never_places_same_entity_twice():
    _, built = replacement_board()
    original = built.snapshot
    both = replace(original, actives={key: entity for key, entity in original.actives.items() if key[0] == "them"})
    options = available_switch_options(both)
    assert set(options) == {"A", "B"}
    selected = selected_switch_choices(options, {"A": "us:1", "B": "us:1"})
    assert selected == {"A": "us:1"}
    preview = apply_switch_choices(both, {"A": "us:1", "B": "us:2"})
    assert preview.active_entity("us", "A") == "us:1"
    assert preview.active_entity("us", "B") == "us:2"


def test_preview_respects_brought_roster_and_known_bench_faints():
    _, built = replacement_board()
    snapshot = replace(built.snapshot, brought={"us": ("Metagross", "Rillaboom", "Incineroar")})
    options = available_switch_options(snapshot)
    assert [option.entity_id for option in options["A"]] == ["us:2"]
    assert options["A"][0].brought_known
    assert available_switch_options(replace(snapshot, fainted_species={"us": ("Metagross", "Rillaboom")})) == {}


def test_preview_disappears_after_sendout_and_at_match_end():
    _, built = replacement_board()
    preview = apply_switch_choices(built.snapshot, {"A": "us:1"})
    observed = replace(preview, phase=Phase.TURN_DECISION)
    assert available_switch_options(observed) == {}
    assert apply_switch_choices(observed, {"A": "us:2"}) is observed
    assert available_switch_options(replace(built.snapshot, match_stage="ended")) == {}
    assert available_switch_options(replace(built.snapshot, match_stage="preview")) == {}


def test_fainted_slot_waits_for_force_switch_menu():
    _, built = replacement_board()
    assert available_switch_options(replace(built.snapshot, phase=Phase.MOVE_SELECTION)) == {}


def test_initial_empty_field_does_not_offer_replacement_preview():
    _, built = replacement_board()
    loading = replace(built.snapshot, phase=Phase.TARGET_SELECTION,
                      actives={}, fainted_species={})
    assert available_switch_options(loading) == {}
    assert available_switch_options(replace(loading, source="direct_reader",
                                           phase=Phase.FORCE_SWITCH)) == {}


def test_pivot_preview_targets_only_the_outgoing_healthy_slot():
    _, built = replacement_board()
    healthy = apply_switch_choices(built.snapshot, {"A": "us:1"})
    pivot = replace(healthy, replacement_slots=("B",))
    options = available_switch_options(pivot)
    assert set(options) == {"B"}
    assert [option.entity_id for option in options["B"]] == ["us:2"]
    preview = apply_switch_choices(pivot, {"B": "us:2"})
    assert preview.active_entity("us", "A") == "us:1"
    assert preview.active_entity("us", "B") == "us:2"


def test_preview_removes_old_move_order_evidence_and_marks_chip():
    _, built = replacement_board()
    original = replace(built.snapshot, observed_speed_order=(("us:0", "them:0", False),))
    preview = apply_switch_choices(original, {"A": "us:1"})
    assert preview.observed_speed_order == ()
    presentation = build_presentation(snapshot=preview, switch_options=available_switch_options(original),
                                      switch_selected={"A": "us:1"})
    assert "Garchomp" in presentation.switch_preview_label
    assert "(preview)" in presentation.chip("us:1").form_label
    assert "Bench preview" in presentation.source_label


def test_worker_calculates_bench_damage_and_speed_without_simulating_entry():
    from src.battle_helper.service import BattleHelperService, HelperConfig
    from src.battle_helper.ui.worker import AnalysisWorker
    from src.battle_helper.ui.requests import AnalysisRequest

    dex, built = replacement_board()
    options = available_switch_options(built.snapshot)
    selected = {"A": "us:2"}
    preview = apply_switch_choices(built.snapshot, selected)
    config = HelperConfig(include_meta_fallback=False, include_public_teams=False)
    worker = AnalysisWorker(helper_config=config)
    worker._service = BattleHelperService(dex=dex, config=config)
    try:
        result = worker._analyze(AnalysisRequest(1, 1, preview, own_sets=built.own_sets,
            switch_options=options, switch_selected=selected, source_kind="recorded"))
        assert not result.engine_error
        assert result.analysis is not None
        assert any(cell.attacker_id == "us:2" and cell.move_id == "woodhammer" and cell.has_damage
                   for cell in result.analysis.outgoing)
        assert any(profile.entity_id == "us:2" and profile.bounds for profile in result.analysis.speed.profiles)
        assert result.trick_room is False
        assert preview.field_conditions.terrain.effect_id == "psychicterrain"
        assert result.switch_selected == selected
        assert result.chip("us:2").form_label.endswith("(preview)")
        speed = next(value for value in result.speed_values if value.entity_id == "us:2")
        assert speed.assumed and "bench placement" in speed.provenance_label
    finally:
        worker.shutdown()


def test_preview_keeps_world_pending_gate():
    _, built = replacement_board()
    original = replace(built.snapshot, coverage=Coverage(fields_missing=("world_data_pending",)))
    preview = apply_switch_choices(original, {"A": "us:1"})
    presentation = build_presentation(snapshot=preview, switch_selected={"A": "us:1"})
    assert presentation.advice_blocked
    assert presentation.damage_by_attacker == {}


def test_combo_selection_and_observed_sendout_clear_preview(qapp, monkeypatch):
    from PySide6.QtWidgets import QComboBox
    from src.battle_helper.ui.controller import HelperController
    from src.battle_helper.ui.main_window import CompanionWindow

    _, built = replacement_board()
    controller = HelperController(start_worker=False, metadata_offline=True)
    class Source:
        name = "spec:replacement"
        index = 0
        current = built
        def __len__(self): return 1
        def latest(self): return self.current
        def seek(self, index): return self.current
        def health(self): return SourceHealth(source=self.name, connected=True)
    source = Source()
    requests = []
    monkeypatch.setattr(controller, "_dispatch", requests.append)
    window = CompanionWindow(controller)
    try:
        controller._install_source(source, "recorded")
        selector = window.findChild(QComboBox, "benchPreviewA")
        assert selector is not None
        controller.toggle_freeze()
        assert not window.findChild(QComboBox, "benchPreviewA").isEnabled()
        controller.select_switch("A", "us:1")
        assert controller.switch_choices == {}
        controller.toggle_freeze()
        selector = window.findChild(QComboBox, "benchPreviewA")
        assert selector.isEnabled()
        selector.setCurrentIndex(selector.findData("us:1"))
        assert controller.switch_choices == {"A": "us:1"}
        assert controller.selected_attacker_id == "us:1"
        assert controller.presentation.chip("us:1").form_label.endswith("(preview)")
        assert source.current.snapshot.active_entity("us", "A") == "us:0"
        controller.reset_switch_preview()
        assert controller.switch_choices == {}
        controller.select_switch("A", "us:1")
        actual = apply_switch_choices(built.snapshot, {"A": "us:2"})
        source.current = replace(built, snapshot=replace(actual, phase=Phase.TURN_DECISION))
        controller._request_current(clear_candidate=False)
        assert controller.switch_choices == {}
        assert controller.presentation.switch_options == {}
        assert controller.presentation.switch_preview_label == ""
    finally:
        window.close()


def test_forced_switch_phase_alone_updates_controls(qapp, monkeypatch):
    from types import SimpleNamespace
    from src.battle_helper.ui.controller import HelperController

    _, built = replacement_board()
    healthy = apply_switch_choices(built.snapshot, {"A": "us:1"})
    normal = replace(healthy, phase=Phase.TURN_DECISION)
    forced = replace(normal, phase=Phase.FORCE_SWITCH)
    assert normal.context_fingerprint() == forced.context_fingerprint()
    controller = HelperController(start_worker=False, metadata_offline=True)
    class Source:
        name = "spec:phase-only"
        index = 0
        current = replace(built, snapshot=normal)
        def latest(self): return self.current
        def health(self): return SourceHealth(source=self.name, connected=True)
        def __len__(self): return 1
    source = Source()
    controller.source = source
    controller.source_kind = "recorded"
    monkeypatch.setattr(controller, "_dispatch", lambda request: None)
    try:
        controller._request_current(clear_candidate=True)
        assert controller.presentation.switch_options == {}
        # A completed prior result makes normal unchanged-board polls skip work.
        controller._presentation = replace(controller.presentation, analysis=SimpleNamespace())
        source.current = replace(built, snapshot=forced)
        controller._request_current(clear_candidate=False)
        assert set(controller.presentation.switch_options) == {"A", "B"}
    finally:
        controller.close()
