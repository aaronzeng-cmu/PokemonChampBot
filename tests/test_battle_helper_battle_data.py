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
    RevealedMove,
    SpeedOrderFact,
    observed,
)
from src.battle_helper.damage import DamageQuery, DamageService
from src.battle_helper.dex import DexUnavailable, get_dex
from src.battle_helper.engine.context import BundleContext, ContextBuilder, EngineContextHandle
from src.battle_helper.providers.champions_battle_data import (
    MEGA_STONE_USAGE_THRESHOLD,
    SCHEMA_VERSION,
    ChampionsBattleDataProvider,
    cross_check_base_stats,
    load_champions_battle_data,
    normalize_species_id,
)
from src.battle_helper.service import BattleHelperService, HelperConfig
from src.battle_helper.speed import SpeedService
from src.battle_helper.stats import final_stats, hp_observed_exact, hp_observed_percent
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
        "charizard": {
            "name": "Charizard",
            "showdown_id": "charizard",
            "moves": [{"name": "Heat Wave", "percent": 90.0}, {"name": "Solar Beam", "percent": 80.0}],
            "items": [
                {"name": "Charizardite Y", "percent": 95.2},
                {"name": "Charizardite X", "percent": 3.7},
            ],
            "abilities": [{"name": "Blaze", "percent": 80.1}],
            "natures": [{"name": "Modest", "percent": 65.2, "raises": "Sp. Atk", "lowers": "Attack"}],
            "spreads": [
                {"rank": 1, "percent": 22.8, "points": {"hp": 2, "atk": 0, "def": 0, "spa": 32, "spd": 0, "spe": 32}},
            ],
            "teammates": [],
        },
        "absol": {
            "name": "Absol",
            "showdown_id": "absol",
            "moves": [{"name": "Knock Off", "percent": 80.0}],
            "items": [
                {"name": "Absolite", "percent": 40.2},
                {"name": "Absolite Z", "percent": 28.5},
                {"name": "Focus Sash", "percent": 10.0},
            ],
            "abilities": [{"name": "Justified", "percent": 50.0}],
            "natures": [{"name": "Jolly", "percent": 60.0, "raises": "Speed", "lowers": "Sp. Atk"}],
            "spreads": [
                {"rank": 1, "percent": 20.0, "points": {"hp": 4, "atk": 32, "def": 0, "spa": 0, "spd": 0, "spe": 30}},
            ],
            "teammates": [],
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


def test_unqualified_indeedee_models_both_forms_without_inventing_a_form_prior(dex):
    data = payload()
    common = {
        "items": [{"name": "Psychic Seed", "percent": 50.0}],
        "abilities": [{"name": "Psychic Surge", "percent": 99.9}],
        "natures": [{"name": "Calm", "percent": 60.0, "raises": "Sp. Def", "lowers": "Attack"}],
        "teammates": [],
    }
    data["species"]["indeedee"] = {
        **common,
        "name": "Indeedee",
        "showdown_id": "indeedee",
        "moves": [{"name": "Expanding Force", "percent": 99.0}],
        "spreads": [{
            "rank": 1,
            "percent": 60.0,
            "points": {"hp": 2, "atk": 0, "def": 0, "spa": 32, "spd": 0, "spe": 32},
        }],
    }
    data["species"]["indeedeef"] = {
        **common,
        "name": "Indeedee Female",
        "showdown_id": "indeedeef",
        "moves": [{"name": "Follow Me", "percent": 99.0}],
        "spreads": [{
            "rank": 1,
            "percent": 55.0,
            "points": {"hp": 32, "atk": 0, "def": 32, "spa": 0, "spd": 2, "spe": 0},
        }],
    }
    form_provider = ChampionsBattleDataProvider(data)
    mon = PokemonState(
        entity_id="them:0",
        side="them",
        slot="A",
        species=observed("Indeedee"),
        base_species=observed("Indeedee"),
        species_candidates=("indeedee", "indeedeef"),
        hp=observed(hp_observed_percent(100)),
    )
    snapshot = BattleSnapshot(
        battle_id="indeedee-forms",
        sequence=1,
        format_id=dex.format_id,
        mons={"them:0": mon},
        actives={("them", "A"): "them:0"},
    )

    bundles = battle_data_bundles(
        snapshot,
        form_provider,
        dex=dex,
        max_bundles=4,
        spreads_per_species=1,
    )
    candidates = [bundle.assignment["them:0"] for bundle in bundles]
    assert {candidate.species for candidate in candidates} == {"Indeedee", "Indeedee-F"}
    assert all(bundle.weight is None and not bundle.has_defensible_weight for bundle in bundles)
    assert all("form_prior_unavailable_probability_withheld" in bundle.notes for bundle in bundles)

    female = next(candidate for candidate in candidates if candidate.species == "Indeedee-F")
    entity, assumptions = ContextBuilder(dex).entity_for_candidate(mon, female)
    assert entity.species == "Indeedee-F"
    assert entity.current_species == "Indeedee-F"
    assert any(note.scope == "opposing form" for note in assumptions)

    resolved_mon = PokemonState(
        entity_id="them:0",
        side="them",
        slot="A",
        species=observed("Indeedee-F"),
        base_species=observed("Indeedee-F"),
        hp=observed(hp_observed_percent(100)),
        revealed_moves=(RevealedMove(move_id="followme"),),
    )
    resolved_snapshot = BattleSnapshot(
        battle_id="indeedee-female-resolved",
        sequence=2,
        format_id=dex.format_id,
        mons={"them:0": resolved_mon},
        actives={("them", "A"): "them:0"},
    )
    resolved_bundles = battle_data_bundles(
        resolved_snapshot,
        form_provider,
        dex=dex,
        max_bundles=4,
        spreads_per_species=1,
    )
    assert resolved_bundles
    assert {bundle.assignment["them:0"].species for bundle in resolved_bundles} == {
        "Indeedee-F"}
    assert all(bundle.has_defensible_weight for bundle in resolved_bundles)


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


def test_wide_inference_pool_preserves_every_per_species_spread(provider, dex):
    bundles = battle_data_bundles(
        snapshot_two_opponents(),
        provider,
        dex=dex,
        max_bundles=5,
        spreads_per_species=3,
    )
    rillaboom_ids = {
        bundle.assignment["them:0"].candidate_id for bundle in bundles
    }
    sneasler_ids = {
        bundle.assignment["them:1"].candidate_id for bundle in bundles
    }
    assert rillaboom_ids == {
        "ingame_spread:rillaboom:0",
        "ingame_spread:rillaboom:1",
        "ingame_spread:rillaboom:2",
    }
    assert sneasler_ids == {
        "ingame_spread:sneasler:0",
        "ingame_spread:sneasler:1",
    }
    assert all(
        "candidate_pool_preserves_each_published_spread" in bundle.notes
        for bundle in bundles
    )


def test_speed_posterior_can_rescue_a_lower_ranked_fast_meta_spread(dex):
    """Stat-point meta builds remain the inference unit, even beyond the UI cap."""
    body = payload()
    body["species"]["armarouge"] = {
        "name": "Armarouge",
        "showdown_id": "armarouge",
        "moves": [{"name": "Armor Cannon", "percent": 90.0}],
        "items": [{"name": "Safety Goggles", "percent": 50.0}],
        "abilities": [{"name": "Flash Fire", "percent": 80.0}],
        "natures": [{"name": "Serious", "percent": 100.0}],
        "spreads": [
            {"rank": 1, "percent": 30.0, "points": {"hp": 32, "atk": 0, "def": 2, "spa": 32, "spd": 0, "spe": 0}},
            {"rank": 2, "percent": 25.0, "points": {"hp": 30, "atk": 0, "def": 2, "spa": 32, "spd": 0, "spe": 2}},
            {"rank": 3, "percent": 20.0, "points": {"hp": 28, "atk": 0, "def": 2, "spa": 32, "spd": 0, "spe": 4}},
            {"rank": 4, "percent": 15.0, "points": {"hp": 26, "atk": 0, "def": 2, "spa": 32, "spd": 0, "spe": 6}},
            {"rank": 5, "percent": 10.0, "points": {"hp": 12, "atk": 0, "def": 2, "spa": 32, "spd": 0, "spe": 20}},
        ],
        "teammates": [],
    }
    provider = ChampionsBattleDataProvider(body)
    ours = PokemonState(
        entity_id="us:0", side="us", slot="A", species=observed("Milotic")
    )
    theirs = PokemonState(
        entity_id="them:0", side="them", slot="A", species=observed("Armarouge")
    )
    snapshot = BattleSnapshot(
        battle_id="speed-meta",
        sequence=1,
        mons={ours.entity_id: ours, theirs.entity_id: theirs},
        actives={("us", "A"): ours.entity_id, ("them", "A"): theirs.entity_id},
        observed_speed_order=(
            SpeedOrderFact(faster="armarouge", slower="milotic", evidence_id="turn-3"),
        ),
    )

    service = BattleHelperService.__new__(BattleHelperService)
    service.dex = dex
    service.battle_data = provider
    service.meta = None
    service.config = HelperConfig(
        max_bundles=4,
        max_inference_bundles=5,
        max_meta_spreads_per_species=5,
    )
    bundles = service.bundles_for(snapshot, ())
    assert len(bundles) == 5
    assert bundles[-1].assignment[theirs.entity_id].candidate_id.endswith(":4")

    reports = {}
    contexts = []
    for index, bundle in enumerate(bundles, start=1):
        candidate = bundle.assignment[theirs.entity_id]
        assert candidate.spread is not None
        opponent_speed = final_stats(
            dex.base_stats("Armarouge"), candidate.spread
        )["spe"]
        contexts.append(
            BundleContext(
                bundle=bundle,
                handle=EngineContextHandle(index, 1, f"meta-{index}"),
            )
        )
        reports[index] = {
            "trick_room": False,
            "speeds": {
                ours.entity_id: {
                    "stored_spe": 108,
                    "effective_spe": 108,
                    "action_speed": 108,
                    "boost_stage": 0,
                },
                theirs.entity_id: {
                    "stored_spe": opponent_speed,
                    "effective_spe": opponent_speed,
                    "action_speed": opponent_speed,
                    "boost_stage": 0,
                },
            },
        }

    class MetaSpeedEngine:
        def speed(self, context_id):
            return reports[context_id]

    inference = SpeedService(MetaSpeedEngine()).infer(snapshot, contexts)
    assert tuple(context.bundle_id for context in inference.contexts) == ("ingame_4",)
    assert inference.view.rejected_bundle_ids == (
        "ingame_0",
        "ingame_1",
        "ingame_2",
        "ingame_3",
    )
    survivor = inference.contexts[0].bundle.assignment[theirs.entity_id]
    assert survivor.spread is not None
    assert survivor.spread.values["spe"] == 20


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


# --- mega stones -----------------------------------------------------------


def test_mega_stone_over_threshold_is_applied_as_the_forme(provider, dex):
    assert MEGA_STONE_USAGE_THRESHOLD == 10.0
    candidates = provider.spread_candidates("Charizard", dex=dex, limit=1)
    assert len(candidates) == 1
    assert candidates[0].item == "Charizardite Y"
    assert candidates[0].mega_species == "Charizard-Mega-Y"
    assert any(note == "mega_assumed:Charizard-Mega-Y" for note in candidates[0].notes)
    assert any(note == "mega_stone_usage=95.2%" for note in candidates[0].notes)
    # Charizardite X at 3.7% stays out.
    assert all(candidate.item != "Charizardite X" for candidate in candidates)


def test_second_mega_stone_over_threshold_is_an_extra_variant(provider, dex):
    candidates = provider.spread_candidates("Absol", dex=dex, limit=1)
    items = {candidate.item for candidate in candidates}
    megas = {candidate.mega_species for candidate in candidates}
    assert items == {"Absolite", "Absolite Z"}
    assert megas == {"Absol-Mega", "Absol-Mega-Z"}
    extra = next(candidate for candidate in candidates if candidate.item == "Absolite Z")
    assert extra.weight == pytest.approx(0.20 * 0.285)
    assert "weight_includes_mega_stone_share" in extra.notes


def test_observed_non_stone_item_does_not_invent_a_mega(provider, dex):
    candidates = provider.spread_candidates("Charizard", dex=dex, limit=1, item="Leftovers")
    assert len(candidates) == 1
    assert candidates[0].item == "Leftovers"
    assert candidates[0].mega_species is None


def test_candidate_with_mega_species_is_calculated_as_mega(provider, dex):
    candidate = provider.spread_candidates("Charizard", dex=dex, limit=1)[0]
    mon = PokemonState(
        entity_id="them:0",
        side="them",
        slot="A",
        species=observed("Charizard"),
        base_species=observed("Charizard"),
        hp=observed(hp_observed_percent(100)),
    )
    entity, assumptions = ContextBuilder(dex).entity_for_candidate(mon, candidate)
    assert entity.mega is True
    assert entity.current_species == "Charizard-Mega-Y"
    # The shared context now resolves the Mega's primary ability explicitly.
    # Base Blaze must not survive and overwrite Drought in the simulator.
    assert entity.ability == "Drought"
    assert any("Charizard-Mega-Y" in note.text for note in assumptions)


def test_confirmed_season_is_labelled_as_the_regulation():
    confirmed = payload()
    confirmed["provenance"]["regulation_confirmed"] = "MC"
    provider = ChampionsBattleDataProvider(confirmed)
    source = provider.source_for(provider.get("Rillaboom"))
    assert "season_confirmed_as_regulation:MC" in source.notes
    assert "season_to_regulation_correspondence_unverified" not in source.notes


def test_local_direct_cache_if_present_has_format_and_records():
    real = load_champions_battle_data()
    if real is None:
        pytest.skip("no local in-game usage cache")
    assert real.format == "Doubles"
    assert real.season
    assert real.species_count > 0
    assert all(entry.showdown_id for entry in real._species.values())
