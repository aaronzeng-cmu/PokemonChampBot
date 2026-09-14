"""Damage aggregation rules, exercised with a stub calculator.

The rules being protected here are the ones that decide what a number is allowed
to claim: which HP interval a KO is measured against, when "guaranteed" may be
said, and when a probability may be quoted at all. A stub calculator keeps those
rules under test without needing Node.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import pytest

from src.battle_helper.contracts import (
    BattleSnapshot,
    CandidateBundle,
    CandidateSource,
    PokemonState,
    Provenance,
    SetCandidate,
    observed,
)
from src.battle_helper.damage import (
    DamageQuery,
    DamageService,
    queries_for_attacker,
    target_hp_interval,
)
from src.battle_helper.engine.context import EngineContextHandle
from src.battle_helper.results import RollDistribution
from src.battle_helper.stats import champions_points_spread, hp_observed_exact, hp_observed_percent


def linear_rolls(low: int, high: int) -> list[int]:
    step = (high - low) / 15
    return [int(round(high - step * index)) for index in range(16)]


class StubCalculator:
    """Returns scripted ladders so the aggregation logic is what gets tested."""

    def __init__(self, ladders: Mapping[str, Mapping[str, Any]]):
        self.ladders = ladders
        self.opened = 0
        self.closed = 0

    def open_context(self, snapshot, *, own_sets=None, candidates=None, hp_preference="high"):
        self.opened += 1
        return EngineContextHandle(
            context_id=self.opened,
            generation=1,
            input_fingerprint=snapshot.context_fingerprint(),
            entities={},
        )

    def close_context(self, handle) -> None:
        self.closed += 1

    def raw_damage(self, handle, queries: Sequence[DamageQuery]):
        out = {}
        for query in queries:
            key = f"{handle.context_id}|{query.key}"
            payload = self.ladders.get(key) or self.ladders.get(query.key) or {}
            out[query.key] = {
                "query_id": query.key,
                "move": query.move.lower().replace(" ", ""),
                "move_name": query.move,
                "category": "Physical",
                "move_type": "Dark",
                "static_base_power": 85,
                "base_power": 85,
                "accuracy": payload.get("accuracy", 100),
                "is_spread": False,
                "type_effectiveness": payload.get("effectiveness", 1.0),
                "type_immune": payload.get("immune", False),
                "immune_reason": payload.get("immune_reason", ""),
                "immune": payload.get("immune", False),
                "rolls": payload.get("rolls", []),
                "crit_rolls": payload.get("crit_rolls", []),
                "target_max_hp": payload.get("max_hp", 191),
                "target_current_hp": payload.get("current_hp", 191),
                "notes": payload.get("notes", []),
                "unsupported": payload.get("unsupported", []),
                "feasibility": {
                    "ability_immune": payload.get("ability_immune", False),
                    "protect_available": payload.get("protect_available", True),
                    "protect_active": False,
                    "breaks_protect": False,
                    "substitute_present": False,
                    "priority_block_candidates": [],
                    "redirect_candidates": payload.get("redirect_candidates", []),
                    "survival_modifiers": payload.get("survival_modifiers", []),
                    "notes": [],
                    "unmodeled_intercepts": payload.get("unmodeled_intercepts", []),
                },
            }
        return out


def snapshot_with(target_hp, *, max_hp=191):
    attacker = PokemonState(
        entity_id="us:0",
        side="us",
        slot="A",
        species=observed("Kingambit"),
        base_species=observed("Kingambit"),
        final_stats=observed({"hp": 207, "atk": 205}),
        hp=observed(hp_observed_exact(207, 207)),
    )
    target = PokemonState(
        entity_id="them:0",
        side="them",
        slot="A",
        species=observed("Rillaboom"),
        base_species=observed("Rillaboom"),
        hp=observed(target_hp),
    )
    return BattleSnapshot(
        battle_id="stub",
        sequence=1,
        format_id="gen9championsvgc2026regmc",
        mons={attacker.entity_id: attacker, target.entity_id: target},
        actives={("us", "A"): "us:0", ("them", "A"): "them:0"},
    )


def bundle(bundle_id, provenance, *, spread=True, weight=None, weight_basis="none", unknown=False):
    candidate = SetCandidate(
        candidate_id=f"{bundle_id}:rillaboom",
        species="Rillaboom",
        spread=champions_points_spread({"hp": 16, "atk": 32}, nature="adamant") if spread else None,
        item="Assault Vest",
        ability="Grassy Surge",
        moves=("Grassy Glide", "Wood Hammer", "U-turn", "Fake Out"),
        source=CandidateSource(kind="published_team", name=bundle_id),
    )
    return CandidateBundle(
        bundle_id=bundle_id,
        label=bundle_id,
        provenance=provenance,
        assignment={"them:0": candidate},
        weight=weight,
        weight_basis=weight_basis,
        is_unknown_alternative=unknown,
    )


def run(service, snapshot, ladders_bundles, *, selected=""):
    bundles = [item[0] for item in ladders_bundles]
    return service.evaluate(
        snapshot,
        [DamageQuery(attacker_id="us:0", target_id="them:0", move="Kowtow Cleave", query_id="q")],
        bundles=bundles,
        selected_bundle_id=selected,
    )


# --- roll distribution ------------------------------------------------------


def test_roll_distribution_reports_range_and_ko_share():
    dist = RollDistribution(tuple(linear_rolls(90, 106)), 191)
    assert dist.low == 90 and dist.high == 106
    assert dist.percent_range == pytest.approx((47.1, 55.5), abs=0.1)
    assert dist.ko_fraction(200) == 0.0
    assert dist.ko_fraction(90) == 1.0
    fraction = dist.ko_fraction(100)
    assert 0.0 < fraction < 1.0
    assert dist.hits_to_ko(191) == (2, 3)


def test_roll_distribution_rejects_a_nonsense_maximum():
    with pytest.raises(ValueError):
        RollDistribution((10,), 0)


# --- HP interval selection --------------------------------------------------


def test_target_interval_is_rederived_for_each_candidate_maximum():
    mon = PokemonState(entity_id="them:0", side="them", hp=observed(hp_observed_percent(74)))
    small = target_hp_interval(mon, 150)
    large = target_hp_interval(mon, 220)
    assert small is not None and large is not None
    assert small.max_hp == 150 and large.max_hp == 220
    assert large.low > small.high


def test_unobserved_hp_falls_back_to_full_and_says_so():
    mon = PokemonState(entity_id="them:0", side="them")
    interval = target_hp_interval(mon, 191)
    assert interval is not None and interval.low == interval.high == 191


# --- KO scope ---------------------------------------------------------------


def test_ko_is_measured_against_the_hp_interval_not_a_point():
    ladders = {"q": {"rolls": linear_rolls(120, 141), "max_hp": 191}}
    service = DamageService(StubCalculator(ladders), dex=None)
    batch = run(service, snapshot_with(hp_observed_percent(74)), [(bundle("t1", Provenance.PUBLISHED_CANDIDATE), None)])
    cell = batch.results[0]
    assert cell.selected is not None
    # 74% of 191 leaves roughly 141-143 HP, so a 120-141 ladder can KO at the
    # bottom of the interval but not at the top.
    assert cell.selected.ko_fraction_best_case > 0
    assert cell.selected.ko_fraction_worst_case == 0.0
    assert cell.ko.possible
    assert not cell.ko.guaranteed_across_candidates


def test_guaranteed_requires_every_candidate_and_a_real_spread():
    ladders = {"q": {"rolls": linear_rolls(200, 230), "max_hp": 191}}
    service = DamageService(StubCalculator(ladders), dex=None)
    snapshot = snapshot_with(hp_observed_percent(100))

    with_spread = run(service, snapshot, [(bundle("t1", Provenance.PUBLISHED_CANDIDATE), None)])
    assert with_spread.results[0].ko.guaranteed_across_candidates
    assert with_spread.results[0].ko.unknown_alternative_retained
    assert "unlisted sets not excluded" in with_spread.results[0].ko.describe()

    without_spread = run(
        service, snapshot, [(bundle("t2", Provenance.META_ASSUMPTION, spread=False), None)]
    )
    ko = without_spread.results[0].ko
    assert ko.possible
    assert not ko.guaranteed_across_candidates
    assert any("minimum defensive investment" in condition for condition in ko.conditions)


def test_unknown_alternative_is_dropped_only_for_purely_observed_bundles():
    ladders = {"q": {"rolls": linear_rolls(200, 230), "max_hp": 191}}
    service = DamageService(StubCalculator(ladders), dex=None)
    snapshot = snapshot_with(hp_observed_exact(191, 191))
    observed_bundle = CandidateBundle(
        bundle_id="observed_only", label="observed", provenance=Provenance.OBSERVED
    )
    batch = service.evaluate(
        snapshot,
        [DamageQuery(attacker_id="us:0", target_id="them:0", move="Kowtow Cleave", query_id="q")],
        bundles=[observed_bundle],
    )
    assert not batch.results[0].ko.unknown_alternative_retained


def test_probability_needs_a_frequency_basis():
    ladders = {"q": {"rolls": linear_rolls(140, 150), "max_hp": 191}}
    snapshot = snapshot_with(hp_observed_exact(145, 191))

    single = DamageService(StubCalculator(ladders), dex=None).evaluate(
        snapshot,
        [DamageQuery(attacker_id="us:0", target_id="them:0", move="Kowtow Cleave", query_id="q")],
        bundles=[bundle("t1", Provenance.PUBLISHED_CANDIDATE)],
    )
    ko = single.results[0].ko
    assert ko.probability_basis == "single_candidate"
    assert 0.0 < (ko.probability or 0.0) < 1.0

    ranked = DamageService(StubCalculator(ladders), dex=None).evaluate(
        snapshot,
        [DamageQuery(attacker_id="us:0", target_id="them:0", move="Kowtow Cleave", query_id="q")],
        bundles=[
            bundle("t1", Provenance.PUBLISHED_CANDIDATE, weight=0.7, weight_basis="match_rank"),
            bundle("t2", Provenance.PUBLISHED_CANDIDATE, weight=0.3, weight_basis="match_rank"),
        ],
    )
    # A match ranking is not a frequency, so no probability may be quoted.
    assert ranked.results[0].ko.probability is None
    assert ranked.results[0].ko.probability_basis == "none"

    weighted = DamageService(StubCalculator(ladders), dex=None).evaluate(
        snapshot,
        [DamageQuery(attacker_id="us:0", target_id="them:0", move="Kowtow Cleave", query_id="q")],
        bundles=[
            bundle("t1", Provenance.META_ASSUMPTION, weight=0.7, weight_basis="usage_frequency"),
            bundle("t2", Provenance.META_ASSUMPTION, weight=0.3, weight_basis="usage_frequency"),
        ],
    )
    assert weighted.results[0].ko.probability_basis == "weighted_candidates"


def test_envelope_spans_candidates_and_selection_is_explicit():
    ladders = {
        "1|q": {"rolls": linear_rolls(100, 118), "max_hp": 191},
        "2|q": {"rolls": linear_rolls(140, 165), "max_hp": 175},
    }
    service = DamageService(StubCalculator(ladders), dex=None)
    snapshot = snapshot_with(hp_observed_percent(100))
    batch = service.evaluate(
        snapshot,
        [DamageQuery(attacker_id="us:0", target_id="them:0", move="Kowtow Cleave", query_id="q")],
        bundles=[bundle("t1", Provenance.PUBLISHED_CANDIDATE), bundle("t2", Provenance.PUBLISHED_CANDIDATE)],
        selected_bundle_id="t2",
    )
    cell = batch.results[0]
    assert len(cell.candidates) == 2
    assert cell.selected is not None and cell.selected.candidate_id == "t2"
    low, high = cell.envelope_percent
    assert low == pytest.approx(52.4, abs=0.2)
    assert high == pytest.approx(94.3, abs=0.2)


def test_immunity_produces_no_rolls_and_an_explanation():
    ladders = {"q": {"rolls": [], "immune": True, "immune_reason": "type_immunity"}}
    service = DamageService(StubCalculator(ladders), dex=None)
    batch = run(service, snapshot_with(hp_observed_percent(100)), [(bundle("t1", Provenance.PUBLISHED_CANDIDATE), None)])
    cell = batch.results[0]
    assert not cell.has_damage
    assert cell.feasibility.immune
    assert "no effect" in cell.describe()
    assert not cell.ko.possible


def test_feasibility_caveats_stay_separate_from_damage():
    ladders = {
        "q": {
            "rolls": linear_rolls(200, 230),
            "max_hp": 191,
            "accuracy": 90,
            "survival_modifiers": [{"holder": "item", "id": "focussash", "kind": "survival"}],
            "redirect_candidates": [{"entity_id": "them:1", "ability": "lightningrod"}],
            "unmodeled_intercepts": [{"holder": "ability", "id": "somethingnew", "handlers": ["onTryHit"]}],
        }
    }
    service = DamageService(StubCalculator(ladders), dex=None)
    batch = run(service, snapshot_with(hp_observed_exact(191, 191)), [(bundle("t1", Provenance.PUBLISHED_CANDIDATE), None)])
    cell = batch.results[0]
    caveats = " ".join(cell.ko.conditions)
    assert "90% accuracy" in caveats
    assert "focussash" in caveats
    assert "lightningrod" in caveats
    assert "somethingnew" in caveats
    assert cell.feasibility.connection_uncertain
    # The damage itself is unaffected by the caveats.
    assert cell.selected is not None and cell.selected.distribution is not None


def test_contexts_are_always_released():
    calculator = StubCalculator({"q": {"rolls": linear_rolls(10, 12)}})
    service = DamageService(calculator, dex=None)
    run(service, snapshot_with(hp_observed_percent(100)), [(bundle("t1", Provenance.PUBLISHED_CANDIDATE), None)])
    assert calculator.opened == calculator.closed == 1


def test_queries_for_attacker_covers_the_grid():
    snapshot = snapshot_with(hp_observed_percent(100))
    attacker = snapshot.mons["us:0"]
    targets = [snapshot.mons["them:0"]]
    queries = queries_for_attacker(attacker, targets, ["Kowtow Cleave", "Sucker Punch"])
    assert len(queries) == 2
    assert {query.move for query in queries} == {"Kowtow Cleave", "Sucker Punch"}
    assert all(query.attacker_label == "Kingambit" for query in queries)
