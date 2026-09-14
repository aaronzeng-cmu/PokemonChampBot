"""Confidence, validation, fallback, and semantic event de-duplication."""

from __future__ import annotations

import pytest

from src.cv_bridge.battle_event_pipeline import (
    BattleEventPipeline,
    BattleTextObservation,
    EventContext,
    EventValidator,
    FallbackResult,
    LocalModelEventFallback,
    OCRCandidate,
    semantic_event_key,
)


def _context() -> EventContext:
    return EventContext(
        species_hints=("gyarados", "azumarill"),
        move_hints=("waterfall", "protect"),
        ally_species=("gyarados",),
        opponent_species=("azumarill",),
        ui_state="ANIMATION",
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_recorded_excadrill_side_ocr_variants_apply_once(reverse):
    # Third Clams capture, frames 424/425. The tracker used to repair the first
    # event's side after the pipeline had already keyed it as an ally move.
    lines = [
        "The Ppposing Excadrill used High Horsepowerl",
        "The opposing Excadrill used High Horsepowerl",
    ]
    if reverse:
        lines.reverse()
    context = EventContext(
        species_hints=("excadrill", "ceruledge", "incineroar"),
        move_hints=("highhorsepower",),
        ally_species=("ceruledge", "incineroar"),
        opponent_species=("excadrill",),
    )
    pipeline = BattleEventPipeline()
    first = pipeline.interpret(BattleTextObservation.from_text(lines[0]), context)
    assert first.should_apply
    assert first.event["is_opponent"] is True
    assert first.semantic_key == semantic_event_key(first.event)
    pipeline.commit(first)
    second = pipeline.interpret(BattleTextObservation.from_text(lines[1]), context)
    assert second.status == "duplicate"
    assert not second.should_apply
    pipeline.reset_window()
    assert pipeline.interpret(BattleTextObservation.from_text(lines[1]), context).should_apply


def test_mirrored_species_moves_remain_distinct_by_explicit_side():
    context = EventContext(
        species_hints=("excadrill",), move_hints=("protect",),
        ally_species=("excadrill",), opponent_species=("excadrill",),
    )
    pipeline = BattleEventPipeline()
    own = pipeline.interpret(BattleTextObservation.from_text("Excadrill used Protect!"), context)
    pipeline.commit(own)
    opponent = pipeline.interpret(BattleTextObservation.from_text("The opposing Excadrill used Protect!"), context)
    assert own.should_apply and opponent.should_apply
    assert own.event["is_opponent"] is False
    assert opponent.event["is_opponent"] is True
    assert own.semantic_key != opponent.semantic_key


class _Fallback:
    def __init__(self, event, confidence=0.95):
        self.event = event
        self.confidence = confidence
        self.calls = 0
        self.last_observation = None

    def interpret(self, observation, context):
        self.calls += 1
        self.last_observation = observation
        return FallbackResult(
            event=self.event,
            confidence=self.confidence,
            raw_output='{"mock":true}',
            recognized_text="Gyarados used Waterfall!",
        )


def test_observation_chooses_highest_confidence_candidate():
    observation = BattleTextObservation(
        candidates=[
            OCRCandidate("Gyaredos used Woterfall", 0.51, "single"),
            OCRCandidate("Gyarados used Waterfall!", 0.94, "temporal"),
        ]
    )
    assert observation.text == "Gyarados used Waterfall!"
    assert observation.confidence == 0.94


def test_deterministic_parser_runs_before_fallback():
    fallback = _Fallback({"type": "faint", "target": "gyarados", "is_opponent": False})
    pipeline = BattleEventPipeline(fallback=fallback)
    decision = pipeline.interpret(
        BattleTextObservation.from_text("Gyarados used Waterfall!"),
        _context(),
    )
    assert decision.status == "accepted"
    assert decision.source == "deterministic"
    assert decision.event["move"] == "waterfall"
    assert fallback.calls == 0


def test_blocked_move_is_validated_as_nonexecuted_event():
    pipeline = BattleEventPipeline()
    decision = pipeline.interpret(
        BattleTextObservation.from_text("Gyarados can't use Protect!"),
        _context(),
    )
    assert decision.status == "accepted"
    assert decision.event is not None
    assert decision.event["type"] == "move_failure"
    assert decision.event["move"] == "protect"


def test_deterministic_stat_copy_is_validated():
    pipeline = BattleEventPipeline()
    decision = pipeline.interpret(
        BattleTextObservation.from_text(
            "The opposing Sylveon copied Sinistcha's stat changes!"
        ),
        EventContext(
            species_hints=("sylveon", "sinistcha"),
            ally_species=("sinistcha",),
            opponent_species=("sylveon",),
            ui_state="ANIMATION",
        ),
    )
    assert decision.status == "accepted"
    assert decision.event["type"] == "stat_copy"
    assert decision.event["target"] == "sylveon"
    assert decision.event["source"] == "sinistcha"


def test_white_herb_restore_passes_strict_validation():
    pipeline = BattleEventPipeline()
    decision = pipeline.interpret(
        BattleTextObservation.from_text(
            "The opposing Azumarill returned its stats to normal using its White Herb!"
        ),
        _context(),
    )
    assert decision.status == "accepted"
    assert decision.event["type"] == "stat_restore"
    assert decision.event["target"] == "azumarill"


def test_focus_sash_consumption_passes_strict_validation():
    pipeline = BattleEventPipeline()
    decision = pipeline.interpret(
        BattleTextObservation.from_text(
            "The opposing Gengar hung on using its Focus Sash!"
        ),
        _context(),
    )
    assert decision.status == "accepted"
    assert decision.event["type"] == "item_lost"
    assert decision.event["item"] == "focussash"


def test_semantic_duplicate_blocks_differently_garbled_line_after_commit():
    pipeline = BattleEventPipeline()
    first = pipeline.interpret(
        BattleTextObservation.from_text("Gyarados's Attack rose!"),
        _context(),
    )
    assert first.should_apply is True
    pipeline.commit(first)

    second = pipeline.interpret(
        BattleTextObservation.from_text("Gyarados Attack rosel"),
        _context(),
    )
    assert second.status == "duplicate"
    assert second.semantic_key == first.semantic_key

    pipeline.reset_window()
    third = pipeline.interpret(
        BattleTextObservation.from_text("Gyarados's Attack rose!"),
        _context(),
    )
    assert third.should_apply is True


def test_ile_opposing_rest_collapses_with_clean_opponent_line():
    context = EventContext(
        species_hints=("snorlax",),
        move_hints=("rest",),
        ally_species=(),
        opponent_species=("snorlax",),
        ui_state="ANIMATION",
    )
    pipeline = BattleEventPipeline()
    first = pipeline.interpret(
        BattleTextObservation.from_text("Ile opposing Snorlax used Resty"),
        context,
    )
    assert first.should_apply is True
    assert first.event is not None and first.event["is_opponent"] is True
    pipeline.commit(first)

    second = pipeline.interpret(
        BattleTextObservation.from_text("The opposing Snorlax used Restl"),
        context,
    )
    assert second.status == "duplicate"
    assert second.semantic_key == first.semantic_key


def test_fallback_is_shadow_only_by_default():
    fallback = _Fallback(
        {
            "type": "faint",
            "target": "gyarados",
            "is_opponent": False,
        }
    )
    pipeline = BattleEventPipeline(fallback=fallback, apply_fallback=False)
    decision = pipeline.interpret(
        BattleTextObservation.from_text("Gyarados looks faint!"),
        _context(),
    )
    assert decision.status == "shadow"
    assert decision.should_apply is False
    assert decision.source == "local_model"


def test_fallback_receives_raw_and_deterministically_refined_candidates():
    fallback = _Fallback(None)
    pipeline = BattleEventPipeline(fallback=fallback)
    pipeline.interpret(
        BattleTextObservation.from_text(
            "The opposing Toucannon started heating up its beakl"
        ),
        _context(),
    )
    assert fallback.last_observation is not None
    sources = {
        candidate.source for candidate in fallback.last_observation.candidates
    }
    assert sources == {"legacy_ocr", "deterministic_refinement"}


def test_fallback_requires_confidence_and_context_consistency():
    event = {
        "type": "faint",
        "target": "gyarados",
        "is_opponent": False,
    }
    low = BattleEventPipeline(
        fallback=_Fallback(event, confidence=0.50),
        apply_fallback=True,
    ).interpret(BattleTextObservation.from_text("Gyarados looks faint!"), _context())
    assert low.status == "rejected"
    assert "confidence" in low.reason

    contradiction = dict(event, is_opponent=True)
    wrong_side = BattleEventPipeline(
        fallback=_Fallback(contradiction),
        apply_fallback=True,
    ).interpret(BattleTextObservation.from_text("Gyarados looks faint!"), _context())
    assert wrong_side.status == "rejected"
    assert any("marked as opponent" in error for error in wrong_side.validation_errors)


def test_high_confidence_valid_fallback_can_be_enabled_explicitly():
    event = {
        "type": "faint",
        "target": "gyarados",
        "is_opponent": False,
    }
    decision = BattleEventPipeline(
        fallback=_Fallback(event),
        apply_fallback=True,
    ).interpret(BattleTextObservation.from_text("Gyarados looks faint!"), _context())
    assert decision.status == "accepted"
    assert decision.should_apply is True


def test_deterministic_absolute_boost_and_self_thaw_pass_validation():
    pipeline = BattleEventPipeline()
    belly = pipeline.interpret(
        BattleTextObservation.from_text(
            "The opposing Snorlax cut its own HP and maximized its Attack!"
        ),
        _context(),
    )
    assert belly.status == "accepted"
    assert belly.should_apply is True
    assert belly.event is not None
    assert belly.event["set_to"] == 6

    thaw = pipeline.interpret(
        BattleTextObservation.from_text("Gyarados's Flare Blitz melted the ice!"),
        _context(),
    )
    assert thaw.status == "accepted"
    assert thaw.should_apply is True
    assert thaw.event is not None
    assert thaw.event["status"] == ""


def test_fallback_cannot_invent_a_move_from_flavor_text():
    event = {
        "type": "move",
        "user": "gyarados",
        "is_opponent": False,
        "move": "waterfall",
    }
    decision = BattleEventPipeline(
        fallback=_Fallback(event),
        apply_fallback=True,
    ).interpret(
        BattleTextObservation.from_text("Gyarados admired the arena lights!"),
        _context(),
    )
    assert decision.status == "rejected"
    assert any("evidence anchor" in error for error in decision.validation_errors)


def test_fallback_cannot_emit_unimplemented_field_effect():
    event = {
        "type": "field_effect",
        "effect": "none",
        "active": True,
        "is_opponent": False,
    }
    decision = BattleEventPipeline(
        fallback=_Fallback(event),
        apply_fallback=True,
    ).interpret(
        BattleTextObservation.from_text("Toxic spikes surrounded your side!"),
        _context(),
    )
    assert decision.status == "rejected"
    assert any("unsupported field effect" in error for error in decision.validation_errors)


def test_model_payload_is_converted_to_tracker_event_shape():
    event = LocalModelEventFallback._event_from_model(
        {
            "event_type": "stat_boost",
            "subject": "Gyarados",
            "is_opponent": False,
            "stats": ["atk", "spe"],
            "amount": 2,
        }
    )
    assert event == {
        "type": "stat_boost",
        "is_opponent": False,
        "target": "gyarados",
        "target_name": "Gyarados",
        "stats": ["atk", "spe"],
        "amount": 2,
    }
    assert semantic_event_key(event) is not None


def test_model_field_event_does_not_gain_an_irrelevant_side():
    event = LocalModelEventFallback._event_from_model(
        {
            "event_type": "weather",
            "weather": "snowscape",
            "is_opponent": True,
        }
    )
    assert event == {"type": "weather", "weather": "snowscape"}


def test_fallback_can_clear_status_only_with_recovery_evidence():
    cleared = {
        "type": "status",
        "target": "gyarados",
        "is_opponent": False,
        "status": "",
    }
    decision = BattleEventPipeline(
        fallback=_Fallback(cleared),
        apply_fallback=True,
    ).interpret(BattleTextObservation.from_text("Gyarados thawed out!"), _context())
    assert decision.status == "accepted"

    unsupported = BattleEventPipeline(
        fallback=_Fallback(cleared),
        apply_fallback=True,
    ).interpret(BattleTextObservation.from_text("Gyarados looks healthy."), _context())
    assert unsupported.status == "rejected"
    assert any("recovery text" in error for error in unsupported.validation_errors)


def test_sent_out_validation_checks_side_and_all_visible_species():
    context = EventContext(
        species_hints=("gyarados", "snorlax", "azumarill"),
        ally_species=("gyarados", "snorlax"),
        opponent_species=("azumarill",),
    )
    validator = EventValidator()
    wrong_side = validator.validate(
        {
            "type": "sent_out",
            "is_opponent": True,
            "species": ["gyarados", "snorlax"],
        },
        context,
        strict_context=True,
        evidence_text="Go! Gyarados and Snorlax!",
    )
    assert any("wrong side" in error for error in wrong_side)
    assert any("Go! announcement" in error for error in wrong_side)

    incomplete = validator.validate(
        {
            "type": "sent_out",
            "is_opponent": False,
            "species": ["gyarados"],
        },
        context,
        strict_context=True,
        evidence_text="Go! Gyarados and Snorlax!",
    )
    assert any("omitted visible species" in error for error in incomplete)

    garbled_second = validator.validate(
        {
            "type": "sent_out",
            "is_opponent": False,
            "species": ["gyarados"],
        },
        context,
        strict_context=True,
        evidence_text="Gol Gyarados and Snorlxl",
    )
    assert any("visible second species" in error for error in garbled_second)


def test_semantic_identity_collapses_battle_only_form_aliases():
    base = {"type": "sent_out", "is_opponent": False, "species": ["floette"]}
    eternal = {
        "type": "sent_out",
        "is_opponent": False,
        "species": ["floetteeternal"],
    }
    assert semantic_event_key(base) == semantic_event_key(eternal)
