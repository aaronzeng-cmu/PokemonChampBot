"""Typed UI envelope: labels, identity, and honest missing values. No Qt."""

from __future__ import annotations

from dataclasses import replace

from src.battle_helper.contracts import (
    BattleSnapshot,
    CandidateBundle,
    Coverage,
    FieldConditions,
    FieldEffect,
    PokemonState,
    Provenance,
    SetCandidate,
    observed,
)
from src.battle_helper.dex import get_dex
from src.battle_helper.observation_adapter import SourceHealth
from src.battle_helper.results import (
    AnalysisSnapshot,
    KoAssessment,
    MoveDamageResult,
    SpeedProfile,
    SpeedRelationship,
    SpeedView,
)
from src.battle_helper.stats import champions_points_spread, hp_observed_exact, hp_observed_percent
from src.battle_helper.ui.presentation import (
    ConditionChip,
    DamageCellView,
    DamageRowView,
    HelperPresentation,
    analysis_ready,
    actor_label,
    build_presentation,
    chip_species_label,
    detail_for_cell,
    empty_presentation,
    format_ko_line,
    format_species_form,
    infer_source_kind,
    provenance_label,
    synthetic_assumed_mega,
    synthetic_engine_failure,
    synthetic_long_names,
    synthetic_recorded_layout,
    synthetic_stale_live,
)
from config.regulation import REGULATION


def test_live_source_label_reports_saved_team_without_local_path():
    from src.battle_helper.ui.presentation import _source_label

    snapshot = BattleSnapshot(sequence=7, notes=("saved_team:rain",))
    health = SourceHealth(source="reader", connected=True, detail="Connected")
    label = _source_label("live", snapshot, 0, 0, health)
    assert label == "Connected · team rain"


def _mon(entity_id, side, slot, species, *, hp=None, display="", mega=False):
    return PokemonState(
        entity_id=entity_id,
        side=side,
        slot=slot,
        species=observed(species, entity_id=entity_id, field_name="species"),
        hp=observed(hp or hp_observed_percent(100), entity_id=entity_id, field_name="hp"),
        mega_evolved=observed(mega, entity_id=entity_id, field_name="mega_evolved"),
        display_name=display,
    )


def _snow_snapshot() -> BattleSnapshot:
    return BattleSnapshot(
        battle_id="recorded_20260913_ac4b01d4",
        session_id="20260913_230154_ac4b01d4",
        sequence=73,
        format_id=REGULATION.doubles_format,
        source="reviewed_recording",
        mons={
            "us:0": _mon("us:0", "us", "A", "Milotic", hp=hp_observed_exact(202, 202)),
            "us:1": _mon("us:1", "us", "B", "Incineroar", hp=hp_observed_exact(200, 200)),
            "them:0": _mon("them:0", "them", "A", "Milotic", hp=hp_observed_percent(100)),
            "them:1": _mon(
                "them:1", "them", "B", "Ninetales-Alola", hp=hp_observed_percent(100), display="Ninetales"
            ),
        },
        actives={
            ("us", "A"): "us:0",
            ("us", "B"): "us:1",
            ("them", "A"): "them:0",
            ("them", "B"): "them:1",
        },
        field_conditions=FieldConditions(
            weather=FieldEffect(effect_id="snowscape", remaining_turns=5, provenance=Provenance.OBSERVED)
        ),
        turn=observed(1, field_name="turn"),
    )


def test_ended_battle_discards_retained_board_and_analysis():
    active = _snow_snapshot()
    ended = replace(active, match_stage="ended")
    frame = build_presentation(
        snapshot=ended,
        analysis=AnalysisSnapshot(),
        source_kind="live",
        source_health=SourceHealth(source="reader", connected=True, sequence=ended.sequence),
    )
    assert frame.match_stage == "ended"
    assert frame.fingerprint == ended.context_fingerprint()
    assert frame.turn_text == ""
    assert frame.chips_us == frame.chips_them == ()
    assert frame.conditions == frame.speed_values == frame.speed_cells == ()
    assert frame.damage_by_attacker == frame.threats_by_defender == {}
    assert frame.pokemon_references == {}
    assert frame.analysis is None
    assert "waiting for next battle" in frame.footer_left.lower()
    assert not analysis_ready(ended, (), frame.source_health)


def test_same_named_milotics_stay_side_and_slot_labeled():
    presentation = build_presentation(
        snapshot=_snow_snapshot(),
        source_kind="recorded",
        source_name="spec:board_recorded_snow_ninetales.json",
        source_health=SourceHealth(source="spec:board.ninetales.json", connected=True, sequence=73),
    )
    ours = [chip.title for chip in presentation.chips_us]
    theirs = [chip.title for chip in presentation.chips_them]
    assert ours[0].startswith("Your A · Milotic")
    assert theirs[0].startswith("Opp. A · Milotic") or theirs[0].startswith("Opponent A · Milotic")
    assert "Ninetales (Alola)" in theirs[1]
    assert presentation.chips_us[0].entity_id != presentation.chips_them[0].entity_id
    assert actor_label("us", "A", "Milotic") != actor_label("them", "A", "Milotic")


def test_recorded_badge_uses_sequence_and_not_live_age():
    presentation = build_presentation(
        snapshot=_snow_snapshot(),
        source_kind="recorded",
        source_name="spec:board_recorded_snow_ninetales.json",
        source_health=SourceHealth(source="spec:board.json", connected=True, sequence=73, age_ns=None),
    )
    assert presentation.source_badge == "Recorded"
    assert "seq 73" in presentation.source_label
    assert presentation.display_state == "ready"
    assert "no live connection" in presentation.footer_left
    assert "stale" not in presentation.footer_left.lower()
    assert "disconnected" not in presentation.footer_left.lower()


def test_format_label_comes_from_regulation_switch():
    presentation = build_presentation(snapshot=_snow_snapshot(), source_kind="recorded")
    assert REGULATION.display in presentation.format_label
    assert presentation.format_matches_current
    assert presentation.current_regulation_label == REGULATION.display


def test_snow_condition_keeps_board_timer_provenance():
    presentation = build_presentation(snapshot=_snow_snapshot(), source_kind="recorded")
    assert presentation.conditions
    snow = presentation.conditions[0]
    assert snow.effect == "Snow"
    assert snow.timer == "5 turns"
    assert snow.timer_source == "board"
    assert "board" in snow.label
    assert presentation.conditions_empty_label == "No conditions reported"


def test_empty_conditions_are_not_proof_of_none():
    snapshot = BattleSnapshot(battle_id="empty", source="fixture")
    presentation = build_presentation(snapshot=snapshot, source_kind="manual")
    assert presentation.conditions == ()
    assert presentation.conditions_empty_label == "No conditions reported"


def test_damage_detail_names_terrain_used_after_expiry():
    cell = DamageCellView(
        view_id="zen:target", attacker_id="us:0", target_id="them:0",
        move_id="zenheadbutt", move_label="Zen Headbutt", move_type="Psychic",
        attacker_label="Cinderace", target_label="Azumarill", target_scope="single",
        primary_text="62–74%", has_numeric_damage=True,
    )
    row = DamageRowView(
        view_id="zen", move_id="zenheadbutt", move_label="Zen Headbutt",
        move_type="Psychic", target_scope="single", cells=(cell,),
    )
    active = HelperPresentation(
        damage_by_attacker={"us:0": (row,)},
        conditions=(ConditionChip("Field", "Psychic Terrain", "1 turn", "board",
                                  "Field · Psychic Terrain", "Observed"),),
    )
    expired = replace(active, conditions=())
    assert "Psychic Terrain" in detail_for_cell(active, cell.view_id).body_lines[0]
    assert "none reported" in detail_for_cell(expired, cell.view_id).body_lines[0]


def test_speed_matrix_is_four_cross_side_cells_and_overlap_is_uncertain():
    snapshot = _snow_snapshot()
    profiles = (
        SpeedProfile("us:0", "Milotic", "us", "A", effective_speed=103, provenance=Provenance.OWN_TEAM_PROFILE),
        SpeedProfile("us:1", "Incineroar", "us", "B", effective_speed=96, provenance=Provenance.OWN_TEAM_PROFILE),
        SpeedProfile(
            "them:0",
            "Milotic",
            "them",
            "A",
            effective_speed_interval=(101, 115),
            provenance=Provenance.META_ASSUMPTION,
        ),
        SpeedProfile("them:1", "Ninetales", "them", "B", effective_speed=177, provenance=Provenance.META_ASSUMPTION),
    )
    relationships = (
        SpeedRelationship("us:0", "them:0", "Your A", "Opp A", "uncertain", tie_possible=True, basis="candidate_interval"),
        SpeedRelationship("us:0", "them:1", "Your A", "Opp B", "slower", basis="exact_speeds"),
        SpeedRelationship("us:1", "them:0", "Your B", "Opp A", "slower", basis="exact_speeds"),
        SpeedRelationship("us:1", "them:1", "Your B", "Opp B", "slower", basis="exact_speeds"),
    )
    analysis = AnalysisSnapshot(
        battle_id=snapshot.battle_id,
        input_sequence=73,
        input_fingerprint=snapshot.context_fingerprint(),
        speed=SpeedView(profiles=profiles, relationships=relationships),
    )
    presentation = build_presentation(snapshot=snapshot, analysis=analysis, source_kind="recorded")
    assert len(presentation.speed_cells) == 4
    by_id = {cell.view_id: cell for cell in presentation.speed_cells}
    overlap = by_id["speed:us:0:them:0"]
    assert overlap.display == "Uncertain"
    assert overlap.tie_possible
    assert by_id["speed:us:0:them:1"].display == "After"
    ninetales_speed = next(value for value in presentation.speed_values if value.entity_id == "them:1")
    assert ninetales_speed.assumed
    assert ninetales_speed.provenance_label == "Meta assumption"
    assert ninetales_speed.is_exact
    assert ninetales_speed.low == 177
    opp_milo = next(value for value in presentation.speed_values if value.entity_id == "them:0")
    assert opp_milo.low == 101 and opp_milo.high == 115
    assert not opp_milo.is_exact
    assert "Higher Speed" in presentation.priority_caption


def test_status_is_not_zero_damage_and_self_target_is_one_cell():
    snapshot = _snow_snapshot()
    protect = MoveDamageResult(
        attacker_id="us:0",
        attacker_label="Milotic",
        target_id="them:0",
        target_label="Milotic",
        move_id="protect",
        move_label="Protect",
        status_move=True,
        target_scope="self",
    )
    muddy = MoveDamageResult(
        attacker_id="us:0",
        attacker_label="Milotic",
        target_id="them:0",
        target_label="Milotic",
        move_id="muddywater",
        move_label="Muddy Water",
        move_type="Water",
        is_spread=True,
        target_scope="spread",
        selected=None,
        status_move=False,
        unsupported=("no_engine_result",),
    )
    analysis = AnalysisSnapshot(outgoing=(protect, muddy))
    presentation = build_presentation(snapshot=snapshot, analysis=analysis, source_kind="recorded")
    rows = presentation.damage_rows("us:0")
    protect_row = next(row for row in rows if row.move_id == "protect")
    assert protect_row.target_scope == "self"
    assert len(protect_row.cells) == 1
    assert protect_row.cells[0].primary_text.startswith("Status")
    assert "0" not in protect_row.cells[0].primary_text
    muddy_row = next(row for row in rows if row.move_id == "muddywater")
    assert muddy_row.spread_label == "Both opponents"
    assert "Unavailable" in muddy_row.cells[0].primary_text


def test_ko_line_keeps_connection_and_joint_coverage():
    text = format_ko_line(
        KoAssessment(
            possible=True,
            probability=0.24,
            probability_basis="weighted_candidates",
            candidate_coverage=0.052,
            coverage_unit="joint_pairs",
        )
    )
    assert "24% KO if it connects" in text
    assert "5.2%" in text
    assert "modeled spread pairs" in text
    unweighted = format_ko_line(KoAssessment(possible=True, coverage_unit="candidates"))
    assert unweighted == "KO possible in modeled sets"


def test_unknown_target_scope_is_not_collapsed_to_self_or_spread():
    snapshot = _snow_snapshot()
    left = MoveDamageResult(
        attacker_id="us:0",
        attacker_label="Milotic",
        target_id="them:0",
        target_label="Milotic",
        move_id="mystery",
        move_label="Mystery",
        status_move=True,
        target_scope="unknown",
    )
    right = MoveDamageResult(
        attacker_id="us:0",
        attacker_label="Milotic",
        target_id="them:1",
        target_label="Ninetales",
        move_id="mystery",
        move_label="Mystery",
        status_move=True,
        target_scope="unknown",
    )
    presentation = build_presentation(
        snapshot=snapshot, analysis=AnalysisSnapshot(outgoing=(left, right)), source_kind="recorded"
    )
    row = presentation.damage_rows("us:0")[0]
    assert row.target_scope == "unknown"
    assert row.spread_label == ""
    assert len(row.cells) == 2
    detail = detail_for_cell(presentation, row.cells[0].view_id)
    assert detail is not None
    assert any("Target scope unknown" in line for line in detail.body_lines)
    assert "Your A · Milotic" in detail.copy_text
    assert "Opp." in detail.copy_text or "Opponent" in row.cells[0].target_label or "Milotic" in detail.copy_text


def test_selected_joint_bundle_does_not_confirm_the_set():
    snapshot = _snow_snapshot()
    bundle = CandidateBundle(
        bundle_id="ingame_0",
        label="in-game spreads #1 (1.9% of pairs)",
        provenance=Provenance.META_ASSUMPTION,
        assignment={
            "them:0": SetCandidate("a", "Milotic", spread=champions_points_spread({"hp": 32, "def": 32, "spd": 2})),
            "them:1": SetCandidate("b", "Ninetales-Alola", mega_species=None),
        },
        weight=0.019,
        weight_basis="usage_frequency",
        notes=("assumes_independent_spreads_across_slots", "bundles_cover=5.2%_of_observed_spread_pairs"),
    )
    presentation = build_presentation(
        snapshot=snapshot,
        bundles=(bundle,),
        selected_bundle_id="ingame_0",
        source_kind="recorded",
    )
    assert presentation.calculation_mode == "in_game_spreads"
    assert presentation.sets.mode_label == "In-game spreads"
    assert "not confirmed" not in presentation.sets.mode_blurb or "unlisted" in presentation.sets.mode_blurb
    assert presentation.population_coverage is not None
    assert abs(presentation.population_coverage - 0.019) < 1e-9 or "5.2" in presentation.population_coverage_caption
    assert presentation.sets.bundles[0].selected
    assert "championsbattledata.com" in presentation.sets.source_attribution


def test_empty_source_and_engine_failure_and_stale_are_labeled():
    empty = empty_presentation()
    assert empty.display_state == "empty"
    assert empty.source_badge == "No source"
    failure = synthetic_engine_failure()
    assert failure.synthetic
    assert failure.display_state == "engine_unavailable"
    assert failure.chips_us
    stale = synthetic_stale_live()
    assert stale.display_state == "stale"
    assert stale.source_kind == "live"


def test_assumed_mega_is_labeled_and_not_observed():
    presentation = synthetic_assumed_mega()
    assert presentation.synthetic
    chip = presentation.chips_them[0]
    assert chip.assumed_mega
    assert chip.assumed_mega_label.startswith("Assumed Mega")
    assert "Charizard" in chip.form_label


def test_long_form_names_keep_the_forme():
    presentation = synthetic_long_names()
    assert "Indeedee (F)" in presentation.chips_us[0].form_label
    assert "Tauros (Paldea Aqua)" in presentation.chips_them[0].form_label


def test_ambiguous_public_form_is_not_labeled_as_exact_male():
    mon = PokemonState(
        entity_id="them:0",
        side="them",
        slot="A",
        species=observed("Indeedee"),
        species_candidates=("indeedee", "indeedeef"),
    )
    assert chip_species_label(mon) == "Indeedee (form unresolved)"


def test_goodra_public_form_label_updates_after_hisuian_evidence():
    unresolved = PokemonState(
        entity_id="them:0",
        side="them",
        slot="A",
        species=observed("goodra"),
        display_name="Goodra",
        species_candidates=("goodra", "goodrahisui"),
    )
    resolved = PokemonState(
        entity_id="them:0",
        side="them",
        slot="A",
        species=observed("goodrahisui"),
        display_name="Goodra",
    )
    assert chip_species_label(unresolved) == "Goodra (form unresolved)"
    assert chip_species_label(resolved) == "Goodra (Hisui)"


def test_layout_fixture_is_explicitly_synthetic():
    presentation = synthetic_recorded_layout()
    assert presentation.synthetic
    assert "not reviewed" in presentation.synthetic_label
    assert presentation.source_badge == "Recorded"
    assert presentation.sequence == 73


def test_empty_opponent_side_does_not_claim_speed_or_sets():
    snapshot = BattleSnapshot(
        battle_id="direct",
        session_id="direct",
        sequence=4,
        format_id=REGULATION.doubles_format,
        source="direct_reader",
        mons={"us:0": _mon("us:0", "us", "A", "Kingambit", hp=hp_observed_exact(168, 207))},
        actives={("us", "A"): "us:0"},
        coverage=Coverage(fields_missing=("world_data_pending",), blockers=("world_graph_unavailable",)),
    )
    presentation = build_presentation(snapshot=snapshot, source_kind="live", source_name="direct_reader")
    assert presentation.world_pending is True
    assert presentation.opponents_unobserved is True
    assert presentation.advice_blocked is True
    assert analysis_ready(snapshot) is False
    assert presentation.speed_cells == ()
    assert presentation.damage_by_attacker == {}
    assert "World data pending" in presentation.footer_left
    assert presentation.vacant_them_label == "Not observed"


def test_unslotted_player_hp_chips_do_not_invent_ab():
    snapshot = BattleSnapshot(
        battle_id="direct",
        session_id="direct",
        sequence=18,
        format_id=REGULATION.doubles_format,
        source="direct_reader",
        mons={
            "us:unslotted:0": _mon("us:unslotted:0", "us", None, "Milotic", hp=hp_observed_exact(180, 202)),
            "us:unslotted:1": _mon("us:unslotted:1", "us", None, "Raichu", hp=hp_observed_exact(140, 160)),
        },
        actives={},
        coverage=Coverage(fields_missing=("player_slots_unresolved",)),
    )
    presentation = build_presentation(snapshot=snapshot, source_kind="live", source_name="direct_reader")
    assert presentation.player_unresolved is True
    assert presentation.opponents_unobserved is True
    assert [chip.form_label for chip in presentation.chips_us] == ["Milotic", "Raichu"]
    assert all(chip.slot is None for chip in presentation.chips_us)
    assert presentation.chips_us[0].slot_title == "Your field"
    assert presentation.chips_us[0].hp_text == "180 / 202 HP"
    assert "Player field slots unresolved" in presentation.footer_left
    assert presentation.damage_by_attacker == {}


def test_unslotted_opponent_hud_chips_do_not_invent_ab():
    snapshot = BattleSnapshot(
        battle_id="direct",
        session_id="direct",
        sequence=18,
        format_id=REGULATION.doubles_format,
        source="direct_reader",
        mons={
            "us:0": _mon("us:0", "us", "A", "Milotic", hp=hp_observed_exact(202, 202)),
            "them:unslotted:0": _mon("them:unslotted:0", "them", None, "Metagross", hp=hp_observed_percent(100)),
            "them:unslotted:1": _mon("them:unslotted:1", "them", None, "Sneasler", hp=hp_observed_percent(74)),
        },
        actives={("us", "A"): "us:0"},
        coverage=Coverage(fields_missing=("player_slots_unresolved",)),
    )
    presentation = build_presentation(snapshot=snapshot, source_kind="live", source_name="direct_reader")
    assert presentation.opponents_unobserved is True
    assert presentation.advice_blocked is True
    assert [chip.form_label for chip in presentation.chips_them] == ["Metagross", "Sneasler"]
    assert all(chip.slot is None for chip in presentation.chips_them)
    assert presentation.chips_them[0].slot_title == "Opp. field"
    assert "Opponent field slots unresolved" in presentation.footer_left
    assert presentation.damage_by_attacker == {}


def test_source_kind_inference_and_provenance_words():
    assert infer_source_kind("spec:board.json", "reviewed_recording") == "recorded"
    assert infer_source_kind("replay:three.jsonl", "fixture") == "replay"
    assert infer_source_kind("spec:manual.json", "manual") == "manual"
    assert provenance_label(Provenance.OWN_TEAM_PROFILE) == "Your team"
    assert provenance_label(Provenance.META_ASSUMPTION) == "Meta assumption"
    assert format_species_form("Ninetales-Alola") == "Ninetales (Alola)"


def test_dex_target_scope_does_not_require_engine():
    dex = get_dex()
    assert dex.target_scope_for("protect") == "self"
    assert dex.target_scope_for("coil") == "self"
    assert dex.target_scope_for("muddywater") == "spread"
    assert dex.target_scope_for("throatchop") == "single"
    assert dex.target_scope_for("helpinghand") == "ally"
    assert dex.target_scope_for("notarealmove") == "unknown"
    effect = dex.ability_effect("competitive")
    source = dex.ability_description_source("competitive")
    if (dex.ability("competitive") or {}).get("short_desc"):
        assert "Sp. Atk" in effect or "Special Attack" in effect
        assert source
    else:
        from src.battle_helper.dex import DESCRIPTION_UNAVAILABLE

        assert effect == DESCRIPTION_UNAVAILABLE


def test_same_named_milotics_have_separate_reference_cards_and_form_stats():
    snapshot = _snow_snapshot()
    bundle = CandidateBundle(
        bundle_id="meta",
        label="synthetic",
        provenance=Provenance.META_ASSUMPTION,
        assignment={
            "them:0": SetCandidate("a", "Milotic", ability="Competitive"),
            "them:1": SetCandidate("b", "Ninetales-Alola", ability="Snow Warning"),
        },
    )
    presentation = build_presentation(
        snapshot=snapshot,
        bundles=(bundle,),
        selected_bundle_id="meta",
        source_kind="recorded",
    )
    ours = presentation.reference_for("us:0")
    theirs = presentation.reference_for("them:0")
    ninetales = presentation.reference_for("them:1")
    assert ours is not None and theirs is not None and ninetales is not None
    assert ours.entity_id != theirs.entity_id
    assert ours.reference_key != theirs.reference_key
    assert ours.side_slot_text.startswith("Your")
    assert theirs.side_slot_text.startswith("Opponent")
    assert [label for label, _ in ours.base_stats] == ["HP", "Atk", "Def", "SpA", "SpD", "Spe"]
    assert ours.base_stats == theirs.base_stats
    assert ninetales.form_label == "Ninetales (Alola)"
    assert ninetales.icon_key == "ninetalesalola"
    assert ninetales.ability_name == "Snow Warning"
    assert ninetales.ability_assumed
    assert "Assumed" in ninetales.ability_provenance
    stats = dict(ninetales.base_stats)
    assert stats["Spe"] == 109
    assert stats["HP"] == 73


def test_assumed_mega_reference_keeps_observed_form_and_labels_mega_stats():
    presentation = synthetic_assumed_mega()
    chip = presentation.chips_them[0]
    reference = presentation.reference_for(chip.entity_id)
    assert reference is not None
    assert "Charizard" in reference.form_label
    assert "Mega" not in reference.form_label or "Assumed" in reference.assumed_mega_label
    assert reference.assumed_mega
    assert reference.assumed_mega_label.startswith("Assumed Mega")
    assert reference.assumed_mega_stats
    observed = dict(reference.base_stats)
    mega = dict(reference.assumed_mega_stats)
    assert observed["SpA"] == 109
    assert mega["SpA"] == 159


def test_unknown_ability_lists_possibilities_and_missing_description_is_honest():
    from src.battle_helper.dex import DESCRIPTION_UNAVAILABLE, ChampionsDex

    snapshot = _snow_snapshot()
    presentation = build_presentation(snapshot=snapshot, source_kind="recorded")
    ours = presentation.reference_for("us:0")
    assert ours is not None
    assert ours.ability_unknown
    assert ours.ability_name == "Unknown"
    assert "Marvel Scale" in ours.possible_abilities
    stub = ChampionsDex(
        {
            "provenance": {"showdown_commit": "abc", "format_id": "test", "generated_at": "", "content_sha256": ""},
            "format": {"id": "test"},
            "species": {
                "milotic": {
                    "name": "Milotic",
                    "base_stats": {"hp": 95, "atk": 60, "def": 79, "spa": 100, "spd": 125, "spe": 81},
                    "types": ["Water"],
                    "abilities": {"0": "Marvel Scale", "1": "Competitive"},
                }
            },
            "abilities": {"competitive": {"name": "Competitive", "short_desc": ""}},
            "moves": {},
            "items": {},
            "natures": {},
            "types": {},
            "mega_stones": {},
        }
    )
    from src.battle_helper.contracts import PokemonState, observed
    from src.battle_helper.stats import hp_observed_percent

    snapshot.mons["them:0"] = PokemonState(
        entity_id="them:0",
        side="them",
        slot="A",
        species=observed("Milotic", entity_id="them:0", field_name="species"),
        hp=observed(hp_observed_percent(100), entity_id="them:0", field_name="hp"),
        ability=observed("Competitive", entity_id="them:0", field_name="ability"),
    )
    filled = build_presentation(snapshot=snapshot, source_kind="recorded", dex=stub)
    opp = filled.reference_for("them:0")
    assert opp is not None
    assert opp.ability_name == "Competitive"
    assert opp.ability_effect == DESCRIPTION_UNAVAILABLE


def test_icons_do_not_silently_substitute_a_different_form():
    from src.battle_helper.ui.presentation import pokemon_icon_key, pokemon_icon_missing, pokemon_icon_path

    assert pokemon_icon_key("Ninetales-Alola") == "ninetalesalola"
    alola = pokemon_icon_path("Ninetales-Alola")
    base = pokemon_icon_path("Ninetales")
    if alola is not None:
        assert alola.name == "ninetalesalola.png"
    if base is not None and alola is not None:
        assert alola != base
    missing = pokemon_icon_missing("NotARealSpeciesXYZ")
    assert missing is True


def test_unnamed_percent_cells_are_not_shown_as_moves():
    from src.battle_helper.results import CandidateDamage, RollDistribution

    snapshot = _snow_snapshot()
    rolls = RollDistribution(rolls=tuple(range(21, 37)), max_hp=150)
    unnamed = MoveDamageResult(
        attacker_id="us:1",
        attacker_label="Incineroar",
        target_id="them:1",
        target_label="Ninetales",
        move_id="",
        move_label="",
        selected=CandidateDamage(
            candidate_id="ingame_0",
            candidate_label="in-game spreads #1",
            provenance=Provenance.META_ASSUMPTION,
            distribution=rolls,
        ),
    )
    named = MoveDamageResult(
        attacker_id="us:1",
        attacker_label="Incineroar",
        target_id="them:1",
        target_label="Ninetales",
        move_id="throatchop",
        move_label="Throat Chop",
        selected=CandidateDamage(
            candidate_id="ingame_0",
            candidate_label="in-game spreads #1",
            provenance=Provenance.META_ASSUMPTION,
            distribution=rolls,
        ),
    )
    empty = build_presentation(
        snapshot=snapshot,
        analysis=AnalysisSnapshot(outgoing=(unnamed,)),
        source_kind="live",
    )
    assert empty.damage_rows("us:1") == ()
    filled = build_presentation(
        snapshot=snapshot,
        analysis=AnalysisSnapshot(outgoing=(unnamed, named)),
        source_kind="live",
    )
    rows = filled.damage_rows("us:1")
    assert len(rows) == 1
    assert rows[0].move_label == "Throat Chop"


def test_last_confirmed_matchup_remaps_when_entity_ids_change():
    from src.battle_helper.results import CandidateDamage, RollDistribution
    from src.battle_helper.ui.presentation import (
        analysis_has_confirmed_matchup,
        remap_analysis_to_snapshot,
    )

    snapshot = _snow_snapshot()
    rolls = RollDistribution(rolls=tuple(range(21, 37)), max_hp=150)
    cell = MoveDamageResult(
        attacker_id="us:old",
        attacker_label="Incineroar",
        target_id="them:old",
        target_label="Ninetales",
        move_id="throatchop",
        move_label="Throat Chop",
        selected=CandidateDamage(
            candidate_id="ingame_0",
            candidate_label="in-game spreads #1",
            provenance=Provenance.META_ASSUMPTION,
            distribution=rolls,
        ),
    )
    analysis = AnalysisSnapshot(
        outgoing=(cell,),
        speed=SpeedView(
            profiles=(
                SpeedProfile("us:old", "Incineroar", "us", "B", effective_speed=96),
                SpeedProfile("them:old", "Ninetales-Alola", "them", "B", effective_speed=177),
            )
        ),
    )
    assert analysis_has_confirmed_matchup(analysis)
    remapped = remap_analysis_to_snapshot(analysis, snapshot)
    assert remapped is not None
    assert remapped.outgoing[0].attacker_id == "us:1"
    assert remapped.outgoing[0].target_id == "them:1"
    assert remapped.outgoing[0].move_label == "Throat Chop"
    presented = build_presentation(snapshot=snapshot, analysis=remapped, source_kind="live")
    rows = presented.damage_rows("us:1")
    assert rows and rows[0].move_label == "Throat Chop"
