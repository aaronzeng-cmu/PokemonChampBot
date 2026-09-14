"""In-game spread frequencies and the weighted bundles built from them.

This is the only source whose weights are real frequencies, so these tests guard
the rules that keep them meaningful: the pairing across categories is modelled and
labelled, the joint across the two slots states its independence assumption, and
the population mass actually covered is reported rather than normalised away.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.battle_helper.contracts import (
    BattleSnapshot,
    PokemonState,
    Provenance,
    observed,
)
from src.battle_helper.damage import DamageQuery, DamageService
from src.battle_helper.dex import DexUnavailable, get_dex
from src.battle_helper.providers.champions_battle_data import (
    SCHEMA_VERSION,
    ChampionsBattleDataProvider,
    cross_check_base_stats,
    load_champions_battle_data,
    normalize_species_id,
)
from src.battle_helper.stats import hp_observed_exact, hp_observed_percent
from src.battle_helper.team_index import battle_data_bundles

from test_battle_helper_damage import StubCalculator, linear_rolls  # type: ignore

FIXTURES = Path(__file__).parent / "fixtures" / "battle_helper"


@pytest.fixture(scope="module")
def dex():
    try:
        return get_dex()
    except DexUnavailable as exc:
        pytest.skip(str(exc))


def payload(**overrides):
    species = {
        "rillaboom": {
            "name": "Rillaboom",
            "showdown_id": "rillaboom",
            "source_path": "battle_data/Doubles/Rillaboom.csv",
            "displayed_base_stats": {"hp": 175, "atk": 145, "def": 110, "spa": 80, "spd": 90, "spe": 105},
            "moves": [
                {"name": "Grassy Glide", "percent": 97.8},
                {"name": "Fake Out", "percent": 95.9},
                {"name": "Wood Hammer", "percent": 80.3},
                {"name": "U-turn", "percent": 54.9},
                {"name": "High Horsepower", "percent": 41.3},
            ],
            "items": [
                {"name": "Miracle Seed", "percent": 52.2},
                {"name": "Life Orb", "percent": 13.1},
            ],
            "abilities": [{"name": "Grassy Surge", "percent": 99.9}],
            "natures": [
                {"name": "Adamant", "percent": 86.6, "raises": "Attack", "lowers": "Sp. Atk"},
                {"name": "Jolly", "percent": 4.6, "raises": "Speed", "lowers": "Sp. Atk"},
                {"name": "Careful", "percent": 4.3, "raises": "Sp. Def", "lowers": "Sp. Atk"},
            ],
            "spreads": [
                {"rank": 1, "percent": 10.6, "points": {"hp": 32, "atk": 32, "def": 0, "spa": 0, "spd": 2, "spe": 0}},
                {"rank": 2, "percent": 8.6, "points": {"hp": 32, "atk": 32, "def": 0, "spa": 0, "spd": 0, "spe": 2}},
                {"rank": 3, "percent": 4.6, "points": {"hp": 18, "atk": 25, "def": 5, "spa": 0, "spd": 10, "spe": 8}},
            ],
            "teammates": ["Salamence", "Sneasler"],
        },
        "sneasler": {
            "name": "Sneasler",
            "showdown_id": "sneasler",
            "displayed_base_stats": {"hp": 155, "atk": 150, "def": 80, "spa": 60, "spd": 100, "spe": 140},
            "moves": [{"name": "Close Combat", "percent": 99.6}, {"name": "Dire Claw", "percent": 89.3}],
            "items": [{"name": "Grassy Seed", "percent": 26.9}],
            "abilities": [{"name": "Unburden", "percent": 86.1}],
            "natures": [
                # Modal nature lowers Speed, which spread 1 invests 32 points in.
                {"name": "Brave", "percent": 51.0, "raises": "Attack", "lowers": "Speed"},
                {"name": "Jolly", "percent": 41.6, "raises": "Speed", "lowers": "Sp. Atk"},
            ],
            "spreads": [
                {"rank": 1, "percent": 47.2, "points": {"hp": 2, "atk": 32, "def": 0, "spa": 0, "spd": 0, "spe": 32}},
                {"rank": 2, "percent": 8.6, "points": {"hp": 0, "atk": 32, "def": 2, "spa": 0, "spd": 0, "spe": 32}},
            ],
            "teammates": ["Rillaboom"],
        },
    }
    body = {
        "schema_version": SCHEMA_VERSION,
        "provenance": {
            "source": "championsbattledata.com",
            "api_base": "https://championsbattledata.com",
            "format": "Doubles",
            "season": "M6",
            "generated_at": "2026-09-14T00:21:48.238Z",
            "fetched_at": "2026-09-14T01:00:00Z",
            "population": "in-game Champions ranked battles",
            "regulation_confirmed": None,
        },
        "species": species,
        "problems": [],
    }
    body.update(overrides)
    return body


@pytest.fixture()
def provider():
    return ChampionsBattleDataProvider(payload())


def snapshot_two_opponents():
    def mon(entity_id, side, slot, species, hp):
        return PokemonState(
            entity_id=entity_id,
            side=side,
            slot=slot,
            species=observed(species),
            base_species=observed(species),
            hp=observed(hp),
        )

    mons = {
        "us:0": mon("us:0", "us", "A", "Kingambit", hp_observed_exact(207, 207)),
        "them:0": mon("them:0", "them", "A", "Rillaboom", hp_observed_percent(100)),
        "them:1": mon("them:1", "them", "B", "Sneasler", hp_observed_percent(100)),
    }
    return BattleSnapshot(
        battle_id="bd",
        sequence=1,
        format_id="gen9championsvgc2026regmc",
        mons=mons,
        actives={("us", "A"): "us:0", ("them", "A"): "them:0", ("them", "B"): "them:1"},
    )


# --- provider ---------------------------------------------------------------


def test_provider_reads_spreads_natures_and_marginals(provider):
    entry = provider.get("Rillaboom")
    assert entry is not None
    assert entry.has_spreads and len(entry.spreads) == 3
    assert entry.spreads[0].points["atk"] == 32
    assert entry.spreads[0].percent == 10.6
    assert entry.top_item() == "Miracle Seed"
    assert entry.top_ability() == "Grassy Surge"
    assert entry.top_moves(4) == ("Grassy Glide", "Fake Out", "Wood Hammer", "U-turn")
    assert entry.natures[0].name == "Adamant"
    assert entry.natures[0].lowers == "spa"
    assert provider.season == "M6"


def test_spread_coverage_is_the_real_population_share(provider):
    entry = provider.get("Rillaboom")
    assert entry is not None
    # 10.6 + 8.6 + 4.6 is well under half; that gap is the point.
    assert entry.spread_coverage(3) == pytest.approx(0.238, abs=0.001)
    assert entry.spread_coverage(1) == pytest.approx(0.106, abs=0.001)


def test_spread_candidates_carry_defensible_frequency_weights(provider, dex):
    candidates = provider.spread_candidates("Rillaboom", dex=dex, limit=3)
    assert len(candidates) == 3
    for candidate in candidates:
        assert candidate.weight_basis == "usage_frequency"
        assert candidate.has_spread
        assert candidate.source.population.startswith("in-game")
        assert any(note.startswith("observed_spread_share=") for note in candidate.notes)
        assert any("published_spreads_cover=" in note for note in candidate.notes)
    assert candidates[0].weight == pytest.approx(0.106)
    # Descending frequency, so the first candidate is the one to show by default.
    assert [c.weight for c in candidates] == sorted([c.weight for c in candidates], reverse=True)


def test_nature_pairing_is_labelled_as_modelled(provider):
    entry = provider.get("Rillaboom")
    assert entry is not None
    nature, note = entry.nature_for(entry.spreads[0])
    assert nature == "Adamant"
    assert note.startswith("nature_paired_from_marginal:Adamant")


def test_nature_pairing_avoids_lowering_an_invested_stat(provider):
    """A modal Brave nature must not be forced onto a 32-Speed spread."""
    entry = provider.get("Sneasler")
    assert entry is not None
    assert entry.natures[0].name == "Brave" and entry.natures[0].lowers == "spe"
    nature, note = entry.nature_for(entry.spreads[0])
    assert nature == "Jolly"
    assert note.startswith("nature_chosen_to_avoid_lowering_invested_stat")


def test_observed_item_and_ability_override_the_marginal(provider, dex):
    candidates = provider.spread_candidates(
        "Rillaboom", dex=dex, limit=1, item="Assault Vest", ability="Overgrow"
    )
    assert candidates[0].item == "Assault Vest"
    assert candidates[0].ability == "Overgrow"


def test_illegal_upstream_spread_is_dropped_not_used():
    broken = payload()
    broken["species"]["rillaboom"]["spreads"].append(
        {"rank": 4, "percent": 1.0, "points": {"hp": 40, "atk": 40, "def": 40, "spa": 0, "spd": 0, "spe": 0}}
    )
    provider = ChampionsBattleDataProvider(broken)
    entry = provider.get("Rillaboom")
    assert entry is not None
    assert len(entry.spreads) == 3
    assert any(problem.startswith("illegal_spread_rank_4") for problem in entry.problems)


def test_form_names_without_a_showdown_id_are_aliased():
    assert normalize_species_id("Floette Form 5") == "floetteeternal"
    assert normalize_species_id("Basculegion Male") == "basculegion"
    assert normalize_species_id("Rillaboom", showdown_id="rillaboom") == "rillaboom"


def test_missing_cache_returns_none_not_an_error(tmp_path):
    assert load_champions_battle_data(tmp_path / "absent.json") is None
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    assert load_champions_battle_data(bad) is None
    stale = tmp_path / "stale.json"
    stale.write_text(json.dumps({"schema_version": 999, "species": {}}), encoding="utf-8")
    assert load_champions_battle_data(stale) is None


def test_displayed_base_stats_confirm_the_champions_stat_formula(provider, dex):
    """The API shows every species at zero investment: base + 75 HP, + 20 else."""
    result = cross_check_base_stats(provider, dex)
    assert result["species_checked"] == 2
    assert result["mismatch_count"] == 0


def test_base_stat_cross_check_detects_a_real_disagreement(dex):
    broken = payload()
    broken["species"]["rillaboom"]["displayed_base_stats"]["atk"] = 999
    result = cross_check_base_stats(ChampionsBattleDataProvider(broken), dex)
    assert result["mismatch_count"] == 1
    assert result["mismatches"][0]["species"] == "rillaboom"


def test_local_cache_if_present_is_consistent_with_the_dex(dex):
    real = load_champions_battle_data()
    if real is None:
        pytest.skip("no local in-game usage cache")
    assert real.species_with_spreads > 0
    result = cross_check_base_stats(real, dex)
    assert result["species_checked"] > 0
    assert result["mismatch_count"] == 0, result["mismatches"]


# --- joint bundles ----------------------------------------------------------


def test_joint_bundles_multiply_marginals_and_say_so(provider, dex):
    snapshot = snapshot_two_opponents()
    bundles = battle_data_bundles(snapshot, provider, dex=dex, max_bundles=4, spreads_per_species=3)
    assert len(bundles) == 4
    for bundle in bundles:
        assert bundle.provenance is Provenance.META_ASSUMPTION
        assert bundle.weight_basis == "usage_frequency"
        assert bundle.has_defensible_weight
        assert set(bundle.assignment) == {"them:0", "them:1"}
        assert "assumes_independent_spreads_across_slots" in bundle.notes
        assert any(note.startswith("bundles_cover=") for note in bundle.notes)
    # Highest joint probability first, and the weight is the product.
    assert bundles[0].weight == pytest.approx(0.106 * 0.472, abs=1e-6)
    assert [b.weight for b in bundles] == sorted([b.weight for b in bundles], reverse=True)


def test_joint_bundle_coverage_is_the_product_mass_not_one(provider, dex):
    snapshot = snapshot_two_opponents()
    bundles = battle_data_bundles(snapshot, provider, dex=dex, max_bundles=4, spreads_per_species=3)
    covered = sum(float(bundle.weight or 0.0) for bundle in bundles)
    assert 0.0 < covered < 0.5, "four pairs cannot cover the population"


def test_no_bundles_when_a_slot_has_no_data(provider, dex):
    snapshot = snapshot_two_opponents()
    mons = dict(snapshot.mons)
    mons["them:1"] = PokemonState(
        entity_id="them:1",
        side="them",
        slot="B",
        species=observed("Torkoal"),
        base_species=observed("Torkoal"),
        hp=observed(hp_observed_percent(100)),
    )
    partial = BattleSnapshot(
        battle_id=snapshot.battle_id,
        sequence=snapshot.sequence,
        format_id=snapshot.format_id,
        mons=mons,
        actives=snapshot.actives,
    )
    # A bundle must assign the whole side or it is not a board; half is refused.
    assert battle_data_bundles(partial, provider, dex=dex) == ()


def test_weighted_bundles_produce_a_ko_probability_with_its_coverage(provider, dex):
    snapshot = snapshot_two_opponents()
    bundles = battle_data_bundles(snapshot, provider, dex=dex, max_bundles=2, spreads_per_species=2)
    assert bundles

    ladders = {"q": {"rolls": linear_rolls(150, 220), "max_hp": 207}}
    service = DamageService(StubCalculator(ladders), dex=dex)
    batch = service.evaluate(
        snapshot,
        [DamageQuery(attacker_id="us:0", target_id="them:0", move="Kowtow Cleave", query_id="q")],
        bundles=bundles,
    )
    ko = batch.results[0].ko
    assert ko.probability_basis == "weighted_candidates"
    assert ko.probability is not None
    assert 0.0 < ko.candidate_coverage < 1.0
    # The share of the population the estimate rests on travels with the number.
    assert "covering" in ko.describe()
    assert ko.unknown_alternative_retained


def test_weighted_bundles_never_claim_a_guaranteed_ko(provider, dex):
    snapshot = snapshot_two_opponents()
    bundles = battle_data_bundles(snapshot, provider, dex=dex, max_bundles=2, spreads_per_species=2)
    ladders = {"q": {"rolls": linear_rolls(400, 460), "max_hp": 207}}
    service = DamageService(StubCalculator(ladders), dex=dex)
    batch = service.evaluate(
        snapshot,
        [DamageQuery(attacker_id="us:0", target_id="them:0", move="Kowtow Cleave", query_id="q")],
        bundles=bundles,
    )
    ko = batch.results[0].ko
    assert ko.possible
    # Overkill against every modelled spread still is not a guarantee while most
    # of the population was never modelled.
    assert not ko.guaranteed_across_candidates
    assert any("observed spreads modelled" in condition for condition in ko.conditions)
