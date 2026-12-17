"""End-to-end analysis through the real engine.

This is the M2 acceptance check in test form: a recorded battle replays through
one code path and every panel describes the same board, with the assumptions
behind the numbers attached to them. Needs Node and the pinned checkout.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from src.battle_helper.contracts import Provenance
from src.battle_helper.dex import DexUnavailable, get_dex
from src.battle_helper.engine import ChampionsEngine, EngineUnavailable
from src.battle_helper.observation_adapter import replay_source
from src.battle_helper.providers.pikalytics import load_pikalytics
from src.battle_helper.render import render_analysis, render_compact_speed_strip
from src.battle_helper.service import BattleHelperService, HelperConfig
from src.battle_helper.spec import snapshot_from_spec
from src.battle_helper.stats import final_stats
from src.battle_helper.team_index import build_team_index
from config.settings import ROOT_DIR

FIXTURES = Path(__file__).parent / "fixtures" / "battle_helper"


@pytest.fixture(scope="module")
def dex():
    try:
        return get_dex()
    except DexUnavailable as exc:
        pytest.skip(str(exc))


@pytest.fixture(scope="module")
def service(dex):
    if shutil.which("node") is None:
        pytest.skip("node is not on PATH")
    try:
        engine = ChampionsEngine()
    except EngineUnavailable as exc:
        pytest.skip(str(exc))
    meta = load_pikalytics()
    instance = BattleHelperService(
        engine=engine,
        dex=dex,
        meta=meta,
        team_index=build_team_index(dex, meta=meta),
        config=HelperConfig(),
    )
    yield instance
    instance.close()


@pytest.fixture(scope="module")
def board(dex):
    spec = json.loads((FIXTURES / "board_reg_mc_turn4.json").read_text(encoding="utf-8"))
    return snapshot_from_spec(spec, dex)


@pytest.fixture(scope="module")
def analysis(service, board):
    return service.analyze(board.snapshot, own_sets=board.own_sets)


def test_analysis_is_stamped_with_its_input(analysis, board):
    assert analysis.input_sequence == board.snapshot.sequence
    assert analysis.input_fingerprint == board.snapshot.context_fingerprint()
    assert analysis.engine_version.startswith("pokemon-showdown-sim")
    assert analysis.dex_version
    assert analysis.candidate_version
    assert "total_ms" in analysis.timings_ms


def test_speed_panel_covers_all_four_actives(analysis):
    profiles = analysis.speed.profiles
    assert len(profiles) == 4
    assert {profile.side for profile in profiles} == {"us", "them"}
    assert all(profile.bounds is not None for profile in profiles)
    # Tailwind is up for us, so both of ours must show it.
    ours = [profile for profile in profiles if profile.side == "us"]
    assert all("Tailwind" in profile.modifiers for profile in ours)
    assert len(analysis.speed.relationships) == 6


def test_our_speed_is_own_profile_and_theirs_is_candidate_derived(analysis):
    for profile in analysis.speed.profiles:
        if profile.side == "us":
            assert profile.provenance in (Provenance.OWN_TEAM_PROFILE, Provenance.MANUAL)
        else:
            assert profile.provenance is not Provenance.OWN_TEAM_PROFILE


def test_outgoing_grid_covers_our_moves_against_both_targets(analysis, board):
    attackers = {cell.attacker_id for cell in analysis.outgoing}
    targets = {cell.target_id for cell in analysis.outgoing}
    assert attackers == {"us:0", "us:1"}
    assert targets == {"them:0", "them:1"}
    kingambit = analysis.outgoing_for("us:0")
    assert len({cell.move_id for cell in kingambit}) == 4
    damaging = [cell for cell in kingambit if cell.has_damage]
    assert damaging
    for cell in damaging:
        assert cell.selected is not None and cell.selected.distribution is not None
        low, high = cell.selected.distribution.percent_range
        assert 0 < low <= high


def test_status_moves_and_immunity_are_explained_not_zeroed(analysis):
    cells = {(cell.move_id, cell.target_id): cell for cell in analysis.outgoing}
    protect = next(cell for key, cell in cells.items() if key[0] == "protect")
    assert protect.status_move and not protect.has_damage
    assert "status move" in protect.describe()


def test_incoming_lists_revealed_attacks_before_possible_ones(analysis):
    kinds = [threat.kind for threat in analysis.incoming]
    assert kinds, "expected incoming threats"
    first_possible = next((index for index, kind in enumerate(kinds) if kind != "revealed"), len(kinds))
    assert all(kind == "revealed" for kind in kinds[:first_possible])
    revealed = [threat for threat in analysis.incoming if threat.is_revealed]
    assert revealed and all(threat.source_label == "seen this battle" for threat in revealed)
    possible = [threat for threat in analysis.incoming if not threat.is_revealed]
    if possible:
        assert all(threat.source_label for threat in possible)


def test_survival_answers_the_question_for_each_of_ours(analysis):
    assert {estimate.entity_id for estimate in analysis.survival} == {"us:0", "us:1"}
    for estimate in analysis.survival:
        assert estimate.hp is not None
        assert estimate.considered_threats > 0
        assert estimate.survives_worst_single_hit in (True, False)
        assert estimate.worst_single_hit_label


def test_conditions_strip_reports_field_and_boosts(analysis):
    labels = [label for _, label, _ in analysis.conditions.entries]
    timers = {label: timer for _, label, timer in analysis.conditions.entries}
    assert "Grassy Terrain" in labels
    assert timers["Grassy Terrain"] == "3 turns"
    assert "Tailwind" in labels
    assert any("atk +1" in label for label in labels)


def test_assumptions_name_their_provenance_and_sources(analysis):
    assert analysis.assumptions
    provenances = {assumption.provenance for assumption in analysis.assumptions}
    assert provenances & {Provenance.DEFAULT, Provenance.PUBLISHED_CANDIDATE, Provenance.META_ASSUMPTION}
    # Anything without a spread must say what that does to the numbers.
    texts = " ".join(assumption.text for assumption in analysis.assumptions)
    if "zero investment" in texts:
        assert "over-estimate" in texts and "under-estimate" in texts


def test_hypotheses_always_include_the_unlisted_alternative(analysis):
    from src.battle_helper.contracts import TeamHypothesis

    hypotheses = [item for item in analysis.hypotheses if isinstance(item, TeamHypothesis)]
    if hypotheses:
        assert any(item.is_unknown_alternative for item in hypotheses)


def test_illegal_species_is_flagged_prominently(service, dex):
    spec = json.loads((FIXTURES / "board_grassy_tailwind.json").read_text(encoding="utf-8"))
    built = snapshot_from_spec(spec, dex)
    analysis = service.analyze(built.snapshot, own_sets=built.own_sets)
    legality = [
        assumption for assumption in analysis.assumptions if assumption.scope == "format legality"
    ]
    # Flutter Mane and Chi-Yu are Past-tier in Champions, so both must be called out.
    assert len(legality) >= 2
    assert all("not legal" in assumption.text for assumption in legality)


def test_selected_bundle_drives_the_headline_number(service, board):
    hypotheses = service.hypotheses_for(board.snapshot)
    bundles = service.bundles_for(board.snapshot, hypotheses)
    if len(bundles) < 2:
        pytest.skip("only one candidate bundle available for this board")
    first = service.analyze(board.snapshot, own_sets=board.own_sets, bundles=bundles)
    service.state.selected_bundle_id = bundles[1].bundle_id
    try:
        second = service.analyze(board.snapshot, own_sets=board.own_sets, bundles=bundles)
    finally:
        service.state.selected_bundle_id = ""
    assert first.outgoing and second.outgoing
    assert first.outgoing[0].selected is not None and second.outgoing[0].selected is not None
    assert first.outgoing[0].selected.candidate_id == bundles[0].bundle_id
    assert second.outgoing[0].selected.candidate_id == bundles[1].bundle_id
    # The envelope does not depend on which candidate is selected.
    assert first.outgoing[0].envelope_percent == second.outgoing[0].envelope_percent


def test_stale_input_is_marked_stale(service, dex):
    spec = json.loads((FIXTURES / "board_reg_mc_turn4.json").read_text(encoding="utf-8"))
    spec["capture_time_ns"] = 1
    built = snapshot_from_spec(spec, dex)
    analysis = service.analyze(built.snapshot, own_sets=built.own_sets)
    assert analysis.stale
    assert analysis.input_age_ns is not None and analysis.input_age_ns > 0


def test_recorded_replay_runs_end_to_end(service, dex):
    source = replay_source(FIXTURES / "replay_three_turns.jsonl", dex)
    assert len(source) == 3
    sequences: list[int] = []
    for index in range(len(source)):
        built = source.seek(index)
        assert built is not None
        analysis = service.analyze(built.snapshot, own_sets=built.own_sets)
        sequences.append(analysis.input_sequence)
        assert analysis.speed.profiles
        assert analysis.outgoing
        text = render_analysis(analysis)
        assert "SPEED" in text and "OUTGOING DAMAGE" in text
    assert sequences == [4, 9, 15]


def test_trick_room_turn_is_reflected_in_the_speed_panel(service, dex):
    source = replay_source(FIXTURES / "replay_three_turns.jsonl", dex)
    built = source.seek(2)
    assert built is not None
    analysis = service.analyze(built.snapshot, own_sets=built.own_sets)
    assert analysis.speed.trick_room
    assert analysis.speed.trick_room_turns == "4 turns"
    # Under Trick Room the slowest of ours should come out ahead of a fast foe.
    ours = [profile for profile in analysis.speed.profiles if profile.side == "us"]
    theirs = [profile for profile in analysis.speed.profiles if profile.side == "them"]
    relationship = next(
        item
        for item in analysis.speed.relationships
        if item.left_id == ours[0].entity_id and item.right_id == theirs[0].entity_id
    )
    assert relationship.trick_room
    assert render_compact_speed_strip(analysis.speed).startswith("TR ")


def test_analysis_stays_within_a_sane_latency_and_reports_breaches(analysis):
    total = analysis.timings_ms["total_ms"]
    assert total < 2000.0, f"analysis took {total:.0f} ms"
    breached = [note for note in analysis.notes if note.startswith("analysis_exceeded_budget")]
    if total > 250.0:
        assert breached, "a budget breach must be reported, not hidden"
    else:
        assert not breached


def test_engine_failure_degrades_visibly_instead_of_raising(service, board, monkeypatch):
    """A dead engine must produce an empty, stale panel, not a crash."""
    from src.battle_helper.engine.client import EngineTimeout

    def explode(*args, **kwargs):
        raise EngineTimeout("engine stopped answering")

    monkeypatch.setattr(service.damage, "evaluate_in_contexts", explode)
    degraded = service.analyze(board.snapshot, own_sets=board.own_sets)
    assert degraded.outgoing == ()
    assert degraded.incoming == ()
    assert degraded.stale, "incomplete results must not look live"
    assert any(entry.startswith("engine_failed:") for entry in degraded.unsupported)
    assert "engine_unavailable_results_incomplete" in degraded.notes

    # The engine itself is untouched, so analysis resumes once the fault clears.
    monkeypatch.undo()
    recovered = service.analyze(board.snapshot, own_sets=board.own_sets)
    assert recovered.outgoing
    assert not any(entry.startswith("engine_failed:") for entry in recovered.unsupported)


def test_text_render_contains_every_panel(analysis):
    text = render_analysis(analysis)
    for heading in (
        "SPEED",
        "OUTGOING DAMAGE",
        "INCOMING DAMAGE",
        "SURVIVAL",
        "CONDITIONS",
        "OPPOSING TEAM CANDIDATES",
        "ASSUMPTIONS",
    ):
        assert heading in text


def _recorded_snow_board(dex):
    spec = json.loads((FIXTURES / "board_recorded_snow_ninetales.json").read_text(encoding="utf-8"))
    spec["our_team_file"] = str(ROOT_DIR / "tests" / "fixtures" / "battle_helper" / "team_recorded_snow_clams.txt")
    return snapshot_from_spec(spec, dex)


def test_live_team_invested_hp_matches_the_recorded_hud(dex):
    """Milotic 202 and Incineroar 200 on frame 000073 match the imported paste."""
    board = _recorded_snow_board(dex)
    by_species = {member.species: member for member in board.members}
    milotic = final_stats(dex.base_stats("Milotic"), by_species["Milotic"].spread)
    incineroar = final_stats(dex.base_stats("Incineroar"), by_species["Incineroar"].spread)
    assert milotic["hp"] == 202
    assert incineroar["hp"] == 200
    assert board.snapshot.active("us", "A").hp.value.current == 202
    assert board.snapshot.active("us", "B").hp.value.current == 200


def test_recorded_snow_board_models_throat_chop_as_resisted(service, dex):
    """Incineroar Throat Chop vs Alolan Ninetales: not very effective, ~15% HUD."""
    board = _recorded_snow_board(dex)
    analysis = service.analyze(board.snapshot, own_sets=board.own_sets)
    labels = [label for _, label, _ in analysis.conditions.entries]
    assert "Snow" in labels
    cells = [
        cell
        for cell in analysis.outgoing
        if cell.move_id == "throatchop" and "ninetales" in cell.target_label.lower()
    ]
    assert cells and cells[0].has_damage
    cell = cells[0]
    assert cell.selected is not None and cell.selected.distribution is not None
    low, high = cell.selected.distribution.percent_range
    # Frame 000133 showed 85% remaining after one resisted hit. The helper
    # should land in that neighbourhood, not a neutral or super-effective band.
    assert high < 40
    assert low > 5
    assert 10 <= ((low + high) / 2) <= 25 or (low <= 15 <= high)
