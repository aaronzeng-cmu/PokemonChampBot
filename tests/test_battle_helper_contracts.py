"""Contracts and spec conversion: provenance must survive the trip.

These tests protect the property the whole feature rests on — that a candidate
spread never becomes an observation, and that an unknown value never becomes a
zero.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.battle_helper.contracts import (
    ASSUMED_PROVENANCE,
    FACTUAL_PROVENANCE,
    BattleSnapshot,
    CandidateBundle,
    Coverage,
    FieldEffect,
    PokemonState,
    Provenance,
    RevealedMove,
    SetCandidate,
    manual,
    observed,
    unknown_alternative,
    unknown_fact,
)
from src.battle_helper.dex import DexUnavailable, get_dex
from src.battle_helper.spec import SpecError, parse_team_paste, snapshot_from_spec
from src.battle_helper.stats import StatSystem, champions_points_spread, hp_observed_percent

FIXTURES = Path(__file__).parent / "fixtures" / "battle_helper"


@pytest.fixture(scope="module")
def dex():
    try:
        return get_dex()
    except DexUnavailable as exc:
        pytest.skip(str(exc))


@pytest.fixture(scope="module")
def board(dex):
    return snapshot_from_spec(json.loads((FIXTURES / "board_reg_mc_turn4.json").read_text(encoding="utf-8")), dex)


def test_unknown_fact_is_not_a_value():
    fact = unknown_fact(entity_id="them:0", field_name="item")
    assert not fact.known
    assert fact.value is None
    assert fact.provenance is Provenance.DEFAULT
    assert not fact.is_factual
    assert fact.or_default("leftovers") == "leftovers"
    assert fact.describe() == "unknown"


def test_provenance_sets_are_disjoint():
    assert not (ASSUMED_PROVENANCE & FACTUAL_PROVENANCE)
    assert Provenance.PUBLISHED_CANDIDATE in ASSUMED_PROVENANCE
    assert Provenance.OBSERVED in FACTUAL_PROVENANCE
    assert Provenance.DEFAULT in ASSUMED_PROVENANCE


def test_only_factual_provenance_counts_as_exact_stats():
    published = SetCandidate(
        candidate_id="x",
        species="Rillaboom",
        spread=champions_points_spread({"hp": 16, "atk": 32}, nature="adamant"),
    )
    mon = PokemonState(
        entity_id="them:0",
        side="them",
        final_stats=unknown_fact(),
        spread=published.spread,
    )
    assert not mon.has_exact_stats

    typed = PokemonState(
        entity_id="us:0",
        side="us",
        final_stats=manual({"hp": 190, "atk": 183}),
    )
    assert typed.has_exact_stats


def test_fact_freshness_uses_validity_window():
    fresh = observed(True, valid_until_ns=1_000)
    assert fresh.is_fresh(500)
    assert not fresh.is_fresh(1_500)
    assert fresh.is_fresh(None)


def test_field_effect_timer_is_honest_about_unknown_duration():
    known = FieldEffect(effect_id="trickroom", remaining_turns=3)
    interval = FieldEffect(effect_id="tailwind", remaining_interval=(1, 3))
    unknown = FieldEffect(effect_id="reflect")
    assert known.describe_timer() == "3 turns"
    assert interval.describe_timer() == "1-3 turns"
    assert unknown.describe_timer() == "? turns"


def test_snapshot_fingerprint_changes_with_the_board(board):
    snapshot = board.snapshot
    baseline = snapshot.context_fingerprint()
    assert baseline == snapshot.context_fingerprint()

    mon = snapshot.active("them", "A")
    assert mon is not None
    changed = snapshot.mons | {
        mon.entity_id: PokemonState(
            entity_id=mon.entity_id,
            side=mon.side,
            slot=mon.slot,
            species=mon.species,
            base_species=mon.base_species,
            hp=observed(hp_observed_percent(30)),
        )
    }
    moved = BattleSnapshot(
        battle_id=snapshot.battle_id,
        sequence=snapshot.sequence + 1,
        format_id=snapshot.format_id,
        mons=changed,
        actives=snapshot.actives,
        field_conditions=snapshot.field_conditions,
    )
    assert moved.context_fingerprint() != baseline


def test_candidate_completeness_and_missing_fields():
    partial = SetCandidate(candidate_id="p", species="Sneasler", moves=("Close Combat",))
    assert partial.missing_fields() == ("spread", "item", "ability", "moves")
    assert partial.completeness < 0.5
    assert partial.stat_system is StatSystem.UNKNOWN

    complete = SetCandidate(
        candidate_id="c",
        species="Sneasler",
        spread=champions_points_spread({"hp": 8, "atk": 32, "spe": 26}, nature="jolly"),
        item="Focus Sash",
        ability="Poison Touch",
        moves=("Close Combat", "Dire Claw", "Fake Out", "Protect"),
    )
    assert complete.missing_fields() == ()
    assert complete.completeness == 1.0
    assert complete.has_spread


def test_unknown_alternative_is_always_marked():
    alternative = unknown_alternative("Rillaboom")
    assert alternative.is_unknown_alternative
    assert alternative.source.kind == "unknown"
    assert not alternative.has_spread


def test_bundle_weight_needs_a_stated_basis():
    ranked = CandidateBundle(
        bundle_id="a", label="a", provenance=Provenance.PUBLISHED_CANDIDATE, weight=0.9, weight_basis="match_rank"
    )
    frequency = CandidateBundle(
        bundle_id="b", label="b", provenance=Provenance.META_ASSUMPTION, weight=0.4, weight_basis="usage_frequency"
    )
    assert not ranked.has_defensible_weight
    assert frequency.has_defensible_weight


def test_revealed_move_does_not_claim_a_slot_index():
    move = RevealedMove(move_id="grassyglide")
    assert move.slot_index is None
    assert move.provenance is Provenance.OBSERVED


# --- spec conversion --------------------------------------------------------


def test_spec_marks_our_team_as_own_profile_and_opponents_as_observed(board):
    snapshot = board.snapshot
    ours = snapshot.active("us", "A")
    theirs = snapshot.active("them", "A")
    assert ours is not None and theirs is not None

    assert ours.species.provenance is Provenance.OWN_TEAM_PROFILE
    assert ours.final_stats.provenance is Provenance.OWN_TEAM_PROFILE
    assert ours.final_stats.known
    assert ours.item.known and ours.ability.known

    assert theirs.species.provenance is Provenance.OBSERVED
    assert not theirs.final_stats.known
    # Item was never revealed for this Pokémon, so it must stay unknown.
    assert not theirs.item.known
    assert theirs.ability.known and theirs.ability.value == "Grassy Surge"


def test_spec_keeps_opposing_hp_as_a_percentage(board):
    theirs = board.snapshot.active("them", "A")
    assert theirs is not None
    observation = theirs.hp.value
    assert observation is not None
    assert observation.percent == 74
    assert observation.maximum is None
    assert not observation.is_exact
    # No maximum HP means no interval until a candidate supplies one.
    assert theirs.hp_interval(None) is None
    assert theirs.hp_interval(191) is not None


def test_spec_our_hp_is_exact(board):
    ours = board.snapshot.active("us", "A")
    assert ours is not None
    observation = ours.hp.value
    assert observation is not None and observation.is_exact
    interval = ours.hp_interval(207)
    assert interval is not None and interval.low == interval.high == 168


def test_spec_records_stable_identity_apart_from_slot(board):
    snapshot = board.snapshot
    entity_ids = {mon.entity_id for mon in snapshot.mons.values()}
    assert len(entity_ids) == len(snapshot.mons)
    for (side, slot), entity_id in snapshot.actives.items():
        mon = snapshot.mons[entity_id]
        assert mon.slot == slot and mon.side == side
    bench = snapshot.bench_for("us")
    assert bench and all(mon.slot is None for mon in bench)


def test_spec_reads_field_conditions_with_timers(board):
    conditions = board.snapshot.field_conditions
    assert conditions.terrain is not None
    assert conditions.terrain.effect_id == "grassyterrain"
    assert conditions.terrain.remaining_turns == 3
    tailwind = conditions.side_effect("us", "tailwind")
    assert tailwind is not None and tailwind.remaining_turns == 3
    assert conditions.trick_room is None


def test_paste_import_tags_the_stat_system_and_keeps_raw_text():
    paste = (
        "Kingambit @ Chople Berry\n"
        "Ability: Defiant\n"
        "Level: 50\n"
        "EVs: 32 HP / 32 Atk / 1 SpD\n"
        "Adamant Nature\n"
        "- Kowtow Cleave\n"
        "- Protect\n"
    )
    members, issues = parse_team_paste(paste)
    assert len(members) == 1
    member = members[0]
    assert member.spread.system is StatSystem.CHAMPIONS_POINTS
    assert member.spread.values["atk"] == 32
    assert member.spread.raw_text.startswith("Kingambit @")
    assert any("assumed_champions_points" in issue for issue in issues)


def test_classic_ev_paste_is_flagged_not_rescaled():
    paste = (
        "Incineroar @ Sitrus Berry\n"
        "Ability: Intimidate\n"
        "Level: 50\n"
        "EVs: 252 HP / 252 Atk / 4 SpD\n"
        "Adamant Nature\n"
        "- Flare Blitz\n"
    )
    members, issues = parse_team_paste(paste)
    member = members[0]
    assert member.spread.system is StatSystem.CLASSIC_EV
    assert member.spread.values["hp"] == 252
    assert any("classic_ev_spread_detected" in issue for issue in issues)


def test_spec_requires_a_species():
    with pytest.raises(SpecError):
        parse_team_paste("@ Sitrus Berry\nAbility: Intimidate\n")


def test_helper_startup_cannot_reach_an_input_executor():
    """The helper is an observer: importing it must not pull in control code.

    Checked by import rather than by convention, because a stray import is how a
    passive tool quietly gains the ability to press buttons.
    """
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    probe = (
        "import sys, importlib\n"
        "for name in ('src.battle_helper.service', 'src.battle_helper.observation_adapter',\n"
        "             'src.battle_helper.render', 'src.battle_helper.team_index'):\n"
        "    importlib.import_module(name)\n"
        "forbidden = [name for name in sys.modules if name.endswith((\n"
        "    'action_executor', 'deploy_session', 'shadow_loop', 'emulator_bridge', 'bc_policy'))]\n"
        "print('|'.join(sorted(forbidden)))\n"
    )
    completed = subprocess.run(
        [sys.executable, "-c", probe], cwd=root, capture_output=True, text=True, check=False
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "", f"helper imported control modules: {completed.stdout.strip()}"


def test_snapshot_staleness_and_age():
    snapshot = BattleSnapshot(capture_time_ns=1_000, coverage=Coverage(blockers=("turn_counter_unavailable",)))
    assert snapshot.age_ns(3_000) == 2_000
    assert snapshot.is_stale(3_000, max_age_ns=1_000)
    assert not snapshot.is_stale(1_500, max_age_ns=1_000)
    assert snapshot.age_ns(None) is None
    assert not snapshot.coverage.complete
