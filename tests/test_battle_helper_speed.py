"""Speed relationships, ties and action order.

Pure arithmetic over :class:`SpeedProfile` values, so no engine is needed. The
engine-backed side (effective Speed itself) is covered by
``tests/test_battle_helper_engine.py``.
"""

from __future__ import annotations

from src.battle_helper.contracts import Provenance
from src.battle_helper.results import SpeedProfile
from src.battle_helper.speed import (
    build_relationships,
    compare_speeds,
    predict_action_order,
    speed_order,
)


def profile(entity_id, label, side, value=None, interval=None, slot="A", stage=0, modifiers=()):
    return SpeedProfile(
        entity_id=entity_id,
        label=label,
        side=side,
        slot=slot,
        raw_speed=value,
        raw_speed_interval=interval if value is None else None,
        effective_speed=value,
        effective_speed_interval=interval,
        provenance=Provenance.OBSERVED,
        boost_stage=stage,
        modifiers=tuple(modifiers),
    )


def test_exact_speeds_give_a_definite_verdict():
    fast = profile("us:0", "Whimsicott", "us", 368)
    slow = profile("them:0", "Rillaboom", "them", 115)
    relationship = compare_speeds(fast, slow)
    assert relationship.verdict == "faster"
    assert relationship.margin == 253
    assert not relationship.tie_possible
    assert relationship.basis == "exact_speeds"


def test_equal_exact_speeds_are_a_tie_not_a_win():
    left = profile("us:0", "Kingambit", "us", 140)
    right = profile("them:0", "Sneasler", "them", 140)
    relationship = compare_speeds(left, right)
    assert relationship.verdict == "tie"
    assert relationship.tie_possible
    assert relationship.margin == 0


def test_overlapping_candidate_ranges_stay_uncertain_and_keep_the_tie():
    left = profile("us:0", "Garchomp", "us", 330)
    right = profile("them:0", "Salamence", "them", None, interval=(200, 340))
    relationship = compare_speeds(left, right)
    assert relationship.verdict == "uncertain"
    assert relationship.tie_possible
    assert relationship.margin is None
    assert relationship.margin_interval == (-10, 130)
    assert relationship.basis == "candidate_interval"


def test_non_overlapping_ranges_resolve_without_claiming_exactness():
    left = profile("us:0", "Whimsicott", "us", 368)
    right = profile("them:0", "Rillaboom", "them", None, interval=(105, 200))
    relationship = compare_speeds(left, right)
    assert relationship.verdict == "faster"
    assert not relationship.tie_possible
    assert relationship.margin is None


def test_trick_room_reverses_the_comparison_but_keeps_the_ranges():
    fast = profile("us:0", "Whimsicott", "us", 368)
    slow = profile("them:0", "Rillaboom", "them", 115)
    normal = compare_speeds(fast, slow)
    reversed_room = compare_speeds(fast, slow, trick_room=True)
    assert normal.verdict == "faster"
    assert reversed_room.verdict == "slower"
    assert reversed_room.trick_room
    assert "trick_room_reverses_equal_priority" in reversed_room.notes


def test_missing_speed_is_unavailable_not_zero():
    known = profile("us:0", "Kingambit", "us", 140)
    unknown = profile("them:0", "Rillaboom", "them", None)
    relationship = compare_speeds(known, unknown)
    assert relationship.verdict == "unavailable"
    assert relationship.basis == "missing_speed"


def test_relationships_put_cross_side_pairs_first():
    profiles = [
        profile("us:0", "Kingambit", "us", 140, slot="A"),
        profile("us:1", "Whimsicott", "us", 368, slot="B"),
        profile("them:0", "Rillaboom", "them", 115, slot="A"),
        profile("them:1", "Sneasler", "them", 182, slot="B"),
    ]
    relationships = build_relationships(profiles)
    assert len(relationships) == 6
    cross = [item for item in relationships[:4]]
    assert all(item.left_id.startswith("us") and item.right_id.startswith("them") for item in cross)


def test_observed_outspeed_clips_opponent_interval():
    from src.battle_helper.contracts import BattleSnapshot
    from src.battle_helper.speed import apply_observed_speed_order

    milotic = profile("us:0", "Milotic", "us", 108)
    armarouge = profile("them:0", "Armarouge", "them", None, interval=(80, 180))
    snapshot = BattleSnapshot(observed_speed_order=(("armarouge", "milotic", False),))
    clipped = apply_observed_speed_order((milotic, armarouge), snapshot, trick_room=False)
    by_id = {item.entity_id: item for item in clipped}
    assert by_id["them:0"].bounds == (108, 180)
    assert by_id["us:0"].bounds == (108, 108)
    relationship = compare_speeds(by_id["them:0"], by_id["us:0"])
    assert relationship.verdict == "uncertain"
    assert relationship.tie_possible


def test_observed_outspeed_still_clips_after_trick_room_turns_on():
    from src.battle_helper.contracts import BattleSnapshot
    from src.battle_helper.speed import apply_observed_speed_order

    milotic = profile("us:0", "Milotic", "us", 108)
    armarouge = profile("them:0", "Armarouge", "them", None, interval=(80, 180))
    snapshot = BattleSnapshot(observed_speed_order=(("armarouge", "milotic", False),))
    clipped = apply_observed_speed_order((milotic, armarouge), snapshot, trick_room=True)
    by_id = {item.entity_id: item for item in clipped}
    assert by_id["them:0"].bounds == (108, 180)
    relationship = compare_speeds(by_id["them:0"], by_id["us:0"], trick_room=True)
    assert relationship.verdict == "uncertain"
    assert relationship.tie_possible


def test_trick_room_observation_clips_the_higher_speed_mon():
    from src.battle_helper.contracts import BattleSnapshot, SpeedOrderFact
    from src.battle_helper.speed import apply_observed_speed_order

    milotic = profile("us:0", "Milotic", "us", 108)
    indeedee = profile("them:0", "Indeedee", "them", None, interval=(70, 160))
    snapshot = BattleSnapshot(
        observed_speed_order=(SpeedOrderFact(faster="milotic", slower="indeedee", trick_room=True),)
    )
    clipped = apply_observed_speed_order((milotic, indeedee), snapshot)
    by_id = {item.entity_id: item for item in clipped}
    assert by_id["them:0"].bounds[1] == 108
    assert by_id["us:0"].bounds == (108, 108)


def test_observed_outspeed_translates_through_later_speed_boost():
    from src.battle_helper.contracts import BattleSnapshot, SpeedOrderFact
    from src.battle_helper.speed import apply_observed_speed_order
    from src.battle_helper.stats import boosted_stat

    milotic = profile("us:0", "Milotic", "us", 108)
    armarouge = SpeedProfile(
        entity_id="them:0",
        label="Armarouge",
        side="them",
        slot="A",
        raw_speed=None,
        raw_speed_interval=(80, 180),
        effective_speed=None,
        effective_speed_interval=(boosted_stat(80, 2), boosted_stat(180, 2)),
        provenance=Provenance.OBSERVED,
        boost_stage=2,
        modifiers=("+2 Speed stage",),
    )
    snapshot = BattleSnapshot(
        observed_speed_order=(SpeedOrderFact(faster="armarouge", slower="milotic"),)
    )
    clipped = apply_observed_speed_order((milotic, armarouge), snapshot)
    by_id = {item.entity_id: item for item in clipped}
    assert by_id["them:0"].raw_speed_interval == (108, 180)
    assert by_id["them:0"].bounds == (boosted_stat(108, 2), boosted_stat(180, 2))


def test_tailwind_at_observation_does_not_overstate_base_speed():
    from src.battle_helper.contracts import BattleSnapshot, SpeedOrderFact
    from src.battle_helper.speed import apply_observed_speed_order

    milotic = profile("us:0", "Milotic", "us", 108)
    armarouge = profile("them:0", "Armarouge", "them", None, interval=(40, 180))
    snapshot = BattleSnapshot(
        observed_speed_order=(
            SpeedOrderFact(faster="armarouge", slower="milotic", faster_tailwind=True),
        )
    )
    clipped = apply_observed_speed_order((milotic, armarouge), snapshot)
    by_id = {item.entity_id: item for item in clipped}
    assert by_id["them:0"].bounds[0] == 54
    assert by_id["them:0"].bounds[1] == 180


def test_later_tailwind_on_the_slower_mon_does_not_force_current_effective():
    from src.battle_helper.contracts import BattleSnapshot, SpeedOrderFact
    from src.battle_helper.speed import apply_observed_speed_order

    milotic = SpeedProfile(
        entity_id="us:0",
        label="Milotic",
        side="us",
        slot="A",
        raw_speed=108,
        effective_speed=216,
        provenance=Provenance.OBSERVED,
        modifiers=("Tailwind",),
    )
    armarouge = profile("them:0", "Armarouge", "them", None, interval=(80, 180))
    snapshot = BattleSnapshot(
        observed_speed_order=(SpeedOrderFact(faster="armarouge", slower="milotic"),)
    )
    clipped = apply_observed_speed_order((milotic, armarouge), snapshot)
    by_id = {item.entity_id: item for item in clipped}
    assert by_id["them:0"].bounds == (108, 180)
    assert by_id["us:0"].bounds == (216, 216)
    relationship = compare_speeds(by_id["them:0"], by_id["us:0"])
    assert relationship.verdict == "slower"


def test_paralysis_at_observation_is_inverted_before_clipping():
    from src.battle_helper.contracts import BattleSnapshot, SpeedOrderFact
    from src.battle_helper.speed import apply_observed_speed_order

    milotic = profile("us:0", "Milotic", "us", 108)
    armarouge = profile("them:0", "Armarouge", "them", None, interval=(80, 180))
    snapshot = BattleSnapshot(
        observed_speed_order=(
            SpeedOrderFact(faster="armarouge", slower="milotic", faster_paralyzed=True),
        )
    )
    clipped = apply_observed_speed_order((milotic, armarouge), snapshot)
    by_id = {item.entity_id: item for item in clipped}
    # This prior cannot satisfy the observation. Keep it recoverably instead of
    # fabricating Speed 218 outside the original 80-180 candidate interval.
    assert by_id["them:0"].bounds == (80, 180)
    assert "observed_speed_order_contradiction" in by_id["them:0"].notes
    slow = profile("us:0", "Incineroar", "us", 80)
    fast = profile("them:0", "Sneasler", "them", 182)

    order = predict_action_order(slow, fast, left_move="Fake Out", right_move="Close Combat", left_priority=3)
    assert order.decided_by == "priority"
    assert order.first_id == "us:0"

    under_room = predict_action_order(
        slow, fast, left_move="Fake Out", right_move="Close Combat", left_priority=3, trick_room=True
    )
    assert under_room.decided_by == "priority"
    assert under_room.first_id == "us:0", "Trick Room does not reorder priority brackets"


def test_strict_order_evidence_rules_out_a_speed_tie():
    from src.battle_helper.contracts import BattleSnapshot, SpeedOrderFact
    from src.battle_helper.speed import apply_observed_speed_order

    milotic = profile("us:0", "Milotic", "us", 108)
    armarouge = profile("them:0", "Armarouge", "them", None, interval=(80, 180))
    snapshot = BattleSnapshot(
        observed_speed_order=(SpeedOrderFact(faster="armarouge", slower="milotic", strict=True),)
    )
    by_id = {
        item.entity_id: item
        for item in apply_observed_speed_order((milotic, armarouge), snapshot)
    }
    assert by_id["them:0"].bounds == (109, 180)


def _posterior_fixture(opponent_speeds):
    from src.battle_helper.contracts import (
        BattleSnapshot,
        CandidateBundle,
        PokemonState,
        SetCandidate,
        SpeedOrderFact,
        observed,
    )
    from src.battle_helper.engine.context import BundleContext, EngineContextHandle
    from src.battle_helper.stats import StatSpread, StatSystem

    ours = PokemonState(
        entity_id="us:0", side="us", slot="A", species=observed("Milotic")
    )
    theirs = PokemonState(
        entity_id="them:0", side="them", slot="A", species=observed("Armarouge")
    )
    snapshot = BattleSnapshot(
        mons={ours.entity_id: ours, theirs.entity_id: theirs},
        actives={("us", "A"): ours.entity_id, ("them", "A"): theirs.entity_id},
        observed_speed_order=(SpeedOrderFact(faster="armarouge", slower="milotic"),),
    )
    contexts = []
    reports = {}
    spread = StatSpread(StatSystem.CHAMPIONS_POINTS, {})
    for index, speed in enumerate(opponent_speeds, start=1):
        bundle = CandidateBundle(
            bundle_id=f"bundle-{index}",
            label=f"candidate {index}",
            provenance=Provenance.PUBLISHED_CANDIDATE,
            assignment={
                theirs.entity_id: SetCandidate(
                    candidate_id=f"set-{index}", species="Armarouge", spread=spread
                )
            },
        )
        contexts.append(
            BundleContext(
                bundle=bundle,
                handle=EngineContextHandle(index, 1, f"context-{index}"),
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
                    "stored_spe": speed,
                    "effective_spe": speed,
                    "action_speed": speed,
                    "boost_stage": 0,
                },
            },
        }

    class FakeEngine:
        def speed(self, context_id):
            return reports[context_id]

    return snapshot, tuple(contexts), FakeEngine()


def test_bundle_posterior_filters_joint_candidates_and_keeps_ties_possible():
    from src.battle_helper.speed import SpeedService

    snapshot, contexts, engine = _posterior_fixture((100, 108, 120))
    inference = SpeedService(engine).infer(snapshot, contexts)
    assert tuple(context.bundle_id for context in inference.contexts) == (
        "bundle-2",
        "bundle-3",
    )
    assert inference.view.rejected_bundle_ids == ("bundle-1",)
    assert inference.view.prior_bundle_count == 3
    assert inference.view.posterior_bundle_count == 2
    opponent = inference.view.profile("them:0")
    assert opponent is not None
    assert opponent.bounds == (108, 120)
    assert opponent.prior_candidate_count == 3
    assert opponent.candidate_count == 2


def test_bundle_posterior_contradiction_retains_the_prior_candidates():
    from src.battle_helper.speed import SpeedService

    snapshot, contexts, engine = _posterior_fixture((90, 100))
    inference = SpeedService(engine).infer(snapshot, contexts)
    assert inference.contexts == contexts
    assert inference.view.posterior_contradiction
    assert inference.view.rejected_bundle_ids == ()
    assert any("prior_retained" in note for note in inference.view.notes)


def _incomplete_gholdengo_fixture():
    from dataclasses import replace
    from src.battle_helper.contracts import SpeedOrderFact, observed

    snapshot, contexts, engine = _posterior_fixture((104,))
    ours = replace(snapshot.mons["us:0"], species=observed("Pelipper"),
                   final_stats=observed({"spe": 128}))
    theirs = replace(snapshot.mons["them:0"], species=observed("Gholdengo"),
                     item=observed("Life Orb"))
    snapshot = replace(snapshot, mons={ours.entity_id: ours, theirs.entity_id: theirs},
        observed_speed_order=(SpeedOrderFact(faster="gholdengo", slower="pelipper"),))
    context = contexts[0]
    candidate = replace(context.bundle.assignment["them:0"], species="Gholdengo",
                        spread=None, item="Life Orb", ability="Good as Gold")
    context = replace(context, bundle=replace(context.bundle, assignment={"them:0": candidate}))
    engine.speed(context.handle.context_id)["speeds"]["us:0"].update(
        stored_spe=128, effective_spe=128, action_speed=128)
    return snapshot, (context,), engine


def test_incomplete_speed_spread_is_a_range_and_observed_order_sets_lower_bound():
    from dataclasses import replace
    from src.battle_helper.dex import get_dex
    from src.battle_helper.speed import SpeedService
    snapshot, contexts, engine = _incomplete_gholdengo_fixture()
    service = SpeedService(engine, dex=get_dex())
    prior = service.infer(replace(snapshot, observed_speed_order=()), contexts)
    assert prior.view.profile("them:0").bounds == (93, 149)
    posterior = service.infer(snapshot, contexts)
    assert posterior.contexts == contexts  # Do not invent an opposing spread for damage.
    assert posterior.view.profile("them:0").bounds == (128, 149)
    assert "observed_speed_order" in posterior.view.profile("them:0").notes
    assert posterior.view.evidence_count == 1
    relation = posterior.view.relationships[0]
    assert relation.verdict == "uncertain" and relation.tie_possible


def test_incomplete_speed_bound_survives_later_tailwind_on_our_side():
    from dataclasses import replace
    from src.battle_helper.contracts import FieldConditions, FieldEffect
    from src.battle_helper.dex import get_dex
    from src.battle_helper.speed import SpeedService
    snapshot, contexts, engine = _incomplete_gholdengo_fixture()
    snapshot = replace(snapshot, field_conditions=FieldConditions(
        side_conditions={"us": (FieldEffect("tailwind", remaining_turns=4),)}))
    engine.speed(1)["speeds"]["us:0"].update(effective_spe=256, action_speed=256)
    view = SpeedService(engine, dex=get_dex()).infer(snapshot, contexts).view
    assert view.profile("us:0").bounds == (256, 256)
    assert view.profile("them:0").bounds == (128, 149)


def test_incomplete_speed_spread_does_not_use_untrusted_or_quick_claw_order():
    from dataclasses import replace
    from src.battle_helper.contracts import observed
    from src.battle_helper.dex import get_dex
    from src.battle_helper.speed import SpeedService
    snapshot, contexts, engine = _incomplete_gholdengo_fixture()
    service = SpeedService(engine, dex=get_dex())
    untrusted = replace(snapshot, observed_speed_order=(
        replace(snapshot.observed_speed_order[0], trusted=False),))
    assert service.infer(untrusted, contexts).view.profile("them:0").bounds == (93, 149)
    mon = replace(snapshot.mons["them:0"], item=observed("Quick Claw"))
    confounded = replace(snapshot, mons={**snapshot.mons, mon.entity_id: mon})
    assert service.infer(confounded, contexts).view.profile("them:0").bounds == (93, 149)


def test_incomplete_spread_with_complex_speed_modifier_is_not_a_fake_exact_stat():
    from src.battle_helper.dex import get_dex
    from src.battle_helper.speed import SpeedService
    snapshot, contexts, engine = _incomplete_gholdengo_fixture()
    engine.speed(1)["speeds"]["them:0"].update(effective_spe=156, action_speed=156)
    view = SpeedService(engine, dex=get_dex()).infer(snapshot, contexts).view
    assert view.profile("them:0").bounds is None
    assert "unknown_speed_spread" in view.profile("them:0").notes


def test_damage_context_cap_keeps_a_selected_posterior_build():
    from src.battle_helper.service import _select_analysis_contexts

    _snapshot, contexts, _engine = _posterior_fixture((90, 100, 110, 120, 130))
    selected = _select_analysis_contexts(
        contexts,
        selected_bundle_id="bundle-5",
        limit=4,
    )
    assert tuple(context.bundle_id for context in selected) == (
        "bundle-1",
        "bundle-2",
        "bundle-3",
        "bundle-5",
    )


def test_untrusted_speed_fact_does_not_filter_candidates():
    from dataclasses import replace

    from src.battle_helper.contracts import SpeedOrderFact
    from src.battle_helper.speed import SpeedService

    snapshot, contexts, engine = _posterior_fixture((90, 120))
    snapshot = replace(
        snapshot,
        observed_speed_order=(
            SpeedOrderFact(
                faster="armarouge",
                slower="milotic",
                trusted=False,
                confounders=("quick_claw_possible",),
            ),
        ),
    )
    inference = SpeedService(engine).infer(snapshot, contexts)
    assert inference.contexts == contexts
    assert inference.view.evidence_count == 0
    assert any("untrusted_or_confounded" in note for note in inference.view.notes)


def test_order_changing_candidate_item_is_not_rejected_as_a_speed_stat():
    from dataclasses import replace

    from src.battle_helper.speed import SpeedService

    snapshot, contexts, engine = _posterior_fixture((90, 120))
    first = contexts[0]
    candidate = first.bundle.assignment["them:0"]
    quick_claw = replace(candidate, item="Quick Claw")
    first = replace(
        first,
        bundle=replace(first.bundle, assignment={"them:0": quick_claw}),
    )
    inference = SpeedService(engine).infer(snapshot, (first, contexts[1]))
    assert tuple(context.bundle_id for context in inference.contexts) == (
        "bundle-1",
        "bundle-2",
    )


def test_speed_fact_parser_is_fail_closed_for_string_booleans_and_bad_stages():
    from src.battle_helper.contracts import parse_speed_order_fact

    fact = parse_speed_order_fact(
        {
            "faster": "Armarouge",
            "slower": "Milotic",
            "trick_room": "false",
            "strict": "false",
            "trusted": "false",
            "faster_boost": "not-a-number",
        }
    )
    assert fact is not None
    assert not fact.trick_room
    assert not fact.strict
    assert not fact.trusted
    assert fact.faster_boost == 0


def test_action_order_within_a_bracket_uses_speed_and_reverses_under_trick_room():
    slow = profile("us:0", "Incineroar", "us", 80)
    fast = profile("them:0", "Sneasler", "them", 182)
    normal = predict_action_order(slow, fast)
    assert normal.decided_by == "speed" and normal.first_id == "them:0"
    room = predict_action_order(slow, fast, trick_room=True)
    assert room.decided_by == "speed" and room.first_id == "us:0"


def test_action_order_reports_uncertainty_rather_than_guessing():
    left = profile("us:0", "Garchomp", "us", 330)
    right = profile("them:0", "Salamence", "them", None, interval=(200, 340))
    order = predict_action_order(left, right)
    assert order.decided_by == "uncertain"
    assert order.first_id is None
    assert "candidate_speeds_overlap" in order.notes


def test_speed_tie_is_reported_as_random_order():
    left = profile("us:0", "Kingambit", "us", 140)
    right = profile("them:0", "Sneasler", "them", 140)
    order = predict_action_order(left, right)
    assert order.decided_by == "tie"
    assert order.tie_possible
    assert "random" in order.describe()


def test_speed_order_flips_under_trick_room():
    profiles = [
        profile("us:0", "Kingambit", "us", 140),
        profile("us:1", "Whimsicott", "us", 368),
        profile("them:0", "Rillaboom", "them", 115),
    ]
    assert speed_order(profiles) == ("us:1", "us:0", "them:0")
    assert speed_order(profiles, trick_room=True) == ("them:0", "us:0", "us:1")


def test_profile_describe_shows_an_interval_when_candidates_disagree():
    ranged = profile("them:0", "Rillaboom", "them", None, interval=(105, 200))
    assert ranged.describe() == "Rillaboom: 105-200"
    assert not ranged.is_exact
    exact = profile("them:0", "Rillaboom", "them", 115)
    assert exact.describe() == "Rillaboom: 115"
    assert exact.is_exact


def test_constant_speed_multiplier_explains_only_spread_independent_effects():
    from src.battle_helper.speed import SpeedSample, _SpeedMods, _constant_speed_multiplier

    mods = _SpeedMods(boost_stage=0, tailwind=False, paralyzed=False)
    sample = SpeedSample("b", None, stored_spe=101, effective_spe=202, action_speed=202)
    swift = {"abilities": {"0": "Swift Swim"}}
    assert _constant_speed_multiplier(sample, mods, swift, None) == 2.0
    # Protosynthesis depends on the spread: never extrapolated, even with a matching ratio.
    assert _constant_speed_multiplier(sample, mods, {"abilities": {"0": "Protosynthesis"}}, None) is None
    # An unexplained ratio stays unknown.
    odd = SpeedSample("b", None, stored_spe=101, effective_spe=170, action_speed=170)
    assert _constant_speed_multiplier(odd, mods, swift, None) is None

    class Scarf:
        ability = None
        item = "Choice Scarf"

    scarf = SpeedSample("b", None, stored_spe=100, effective_spe=150, action_speed=150)
    assert _constant_speed_multiplier(scarf, mods, {"abilities": {"0": "Pressure"}}, Scarf()) == 1.5
