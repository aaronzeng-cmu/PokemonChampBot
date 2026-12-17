"""Offline scorecard checks that require neither a camera nor a checkpoint."""
import json

from scripts import evaluate_switch_advisor_replay as replay


def test_retired_recordings_are_development_even_with_original_acceptance_labels():
    inventory = json.loads(replay.DEFAULT_INVENTORY.read_text(encoding="utf-8"))
    for version in (1, 2):
        labels = replay.DEFAULT_INVENTORY.with_name(f"labeled_acceptance_v{version}.json")
        session = json.loads(labels.read_text(encoding="utf-8"))["sessions"][0]
        assert replay._evaluation_split(session, inventory) == "dev"


def test_acceptance_requires_agreement_on_session_and_recording():
    session = {"session_id": "new", "video_file": "new.mkv", "split": "acceptance"}
    assert replay._evaluation_split(session, {"sessions": [session]}) == "acceptance"
    assert replay._evaluation_split(session, {}) == "dev"
    assert replay._evaluation_split(session, {"sessions": [dict(session, video_file="old.mkv")]}) == "dev"
    retired = dict(session, session_id="old", split="dev")
    assert replay._evaluation_split(session, {"sessions": [session, retired]}) == "dev"
    assert replay._evaluation_split(dict(session, split="dev"), {"sessions": [session]}) == "dev"


def test_first_advice_records_hp_before_correction_and_excludes_uncovered_windows():
    phase = "TURN_DECISION"
    slots = {
        "ally_a": dict(status="OCCUPIED", species_id="incineroar", hp=202, max_hp=202),
        "opp_a": dict(status="OCCUPIED", species_id="heatran", hp_pct=100),
    }
    decision = dict(decision_id="t3", turn=3, phase=phase, start_s=230, end_s=236, slots=slots)
    missed = dict(decision, decision_id="t4", turn=4, start_s=250, end_s=255)
    session = dict(session_id="battle", battles=[dict(battle_index=1, decisions=[decision, missed])])
    rec = dict(phase=phase, top_command="move 1 1", top_human="move")
    first = {"ally_a": dict(slots["ally_a"], hp=190), "opp_a": dict(slots["opp_a"], hp_pct=95)}

    def frame(t, board, *, issued=True, screen=phase):
        state = dict(rec=rec if issued else None, hud_rec=rec, slots=board, advice_status="ready", policy_ms=None)
        return dict(t_s=t, physical_screen=screen, candidate=state)

    trace = [
        frame(232, first), frame(236, slots), frame(237, slots, issued=False, screen="ANIMATION"),
        frame(251, slots, issued=False),
    ]
    score = replay._score_session_trace(session, trace, "candidate")
    result = replay._aggregate_system([score], [])
    fields = result["field_accuracy"]
    assert fields["first_advice_ally_exact_hp"] == dict(matched=0, total=1, rate=0)
    assert fields["first_advice_opp_hp_within_5pct"]["matched"] == 1
    assert fields["ally_exact_hp"] == dict(matched=2, total=2, rate=1)
    assert result["per_decision"][0]["first_advice_slots"] == first
    assert result["per_decision"][0]["final_slots"] == slots
    assert result["per_decision"][1]["first_advice_slots"] is None
    assert result["hud_flag_times_s_by_session"] == {"battle": [237]}
    assert result["safety_and_correctness_counts"]["duplicate_recs_same_turn_unchanged"] == 1
