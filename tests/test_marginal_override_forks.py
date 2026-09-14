from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.doubles.rl.marginal_override_forks import (
    build_event_source,
    event_agent_side,
    event_candidate,
    load_override_events,
    load_snapshot_index,
    normalize_showdown_choice,
    override_event_id,
    resolve_event_snapshot,
    source_observation_complete,
)


def _event() -> dict:
    return {
        "source": {
            "battle_tag": "battle-1",
            "trace_decision_index": 4,
            "request_fingerprint": "abc",
            "orientation": "candidate_challenges",
            "learner_team_id": "team-a",
            "learner_family_id": "family-a",
            "opponent_team_id": "team-b",
            "opponent_family_id": "family-b",
        },
        "baseline": [7, 8],
        "selected": [9, 8],
        "baseline_showdown_choice": "/choose move 1, move 2 +1",
        "selected_showdown_choice": "move 3, move 2 +1",
    }


def test_event_id_is_stable_and_orientation_maps_to_agent_side() -> None:
    event = _event()
    assert override_event_id(event) == (
        "battle-1|decision=4|fingerprint=abc"
    )
    assert event_agent_side(event) == "p1"
    event["source"]["orientation"] = "opponent_challenges"
    assert event_agent_side(event) == "p2"


def test_candidates_keep_canonical_ids_and_normalize_commands() -> None:
    event = _event()
    baseline = event_candidate(event, "baseline")
    selected = event_candidate(event, "selected")
    assert baseline is not None and selected is not None
    assert baseline.action_pair == (7, 8)
    assert baseline.choice == "move 1, move 2 +1"
    assert selected.action_pair == (9, 8)
    assert normalize_showdown_choice("/choose move 4, pass") == "move 4, pass"


def test_snapshot_index_supports_relative_paths_and_envelopes(tmp_path: Path) -> None:
    event = _event()
    snapshot_path = tmp_path / "snapshot.json"
    snapshot_path.write_text(
        json.dumps({"snapshot": {"turn": 3}, "source": {"agent_side": "p1"}}),
        encoding="utf-8",
    )
    index_path = tmp_path / "index.json"
    index_path.write_text(
        json.dumps(
            {
                "events": [
                    {
                        "event_id": override_event_id(event),
                        "path": snapshot_path.name,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    index = load_snapshot_index(index_path)
    resolved = resolve_event_snapshot(event, index)
    assert resolved is not None
    assert resolved["snapshot"] == {"turn": 3}
    assert resolved["source"] == {"agent_side": "p1"}


def test_inline_snapshot_never_uses_packet_as_state() -> None:
    event = _event()
    event["packet"] = {"tokens": [[1, 2]]}
    assert resolve_event_snapshot(event) is None
    event["snapshot"] = {"turn": 2, "requestState": "move"}
    resolved = resolve_event_snapshot(event)
    assert resolved is not None
    assert resolved["snapshot"]["requestState"] == "move"


def test_load_override_events_adds_ids_for_historical_queue(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    path.write_text(json.dumps(_event()) + "\n", encoding="utf-8")
    rows = load_override_events(path)
    assert rows[0]["event_id"] == "battle-1|decision=4|fingerprint=abc"


def test_build_event_source_binds_snapshot_hash_and_metadata() -> None:
    event = _event()
    source = build_event_source(
        event,
        {"turn": 2},
        {
            "agent_side": "p1",
            "tokens": [[1]],
            "mask_slot0": [True],
            "mask_slot1": [True],
            "roster_species": ["camerupt"],
            "request_type": "move",
            "feature_contract": {"schema": 1},
        },
        source_state_hash="a" * 64,
    )
    assert source.source_state_hash == "a" * 64
    assert source.battle_id == "battle-1"
    assert source.team_provenance["learner_family_id"] == "family-a"
    assert source_observation_complete(source)


def test_source_hash_mismatch_is_rejected() -> None:
    event = _event()
    with pytest.raises(ValueError, match="source_state_hash"):
        build_event_source(
            event,
            {"turn": 2},
            {"source_state_hash": "b" * 64},
            source_state_hash="a" * 64,
        )

