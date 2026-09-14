from __future__ import annotations

from dataclasses import replace

from scripts.run_counterfactual_mirrored_validation import (
    _mirror_mapping,
    _paired_comparison,
    _packet,
    opposite_side,
    select_sources,
)
from src.doubles.rl.state_fork_collector import CounterfactualCandidate, CounterfactualSource, ForkSample


def _source(source_hash: str, side: str, request: str, forced: bool = False) -> CounterfactualSource:
    return CounterfactualSource(
        source_state_hash=source_hash,
        agent_side=side,
        battle_id=f"battle-{source_hash}",
        source_state_id=f"battle-{source_hash}:state_000",
        tokens=[[[1] * 25] * 13],
        mask_slot0=[True],
        mask_slot1=[True],
        roster_species=("a", "b", "c", "d", "e", "f"),
        request_type=request,
        force_switch=(forced, False),
        team_provenance={"agent_side": side, "opponent_side": opposite_side(side)},
    )


def _sample(source: CounterfactualSource, seed: int, value: float) -> ForkSample:
    candidate = CounterfactualCandidate(7, 8, "move 1, move 1", True, None)
    return ForkSample(
        source_state_hash=source.source_state_hash,
        source_state_id=source.source_state_id,
        action=candidate.to_dict(),
        candidate=candidate,
        return_value=value,
        prng_seed=seed,
        opponent_policy_id="opponent:v3a",
        opponent_checkpoint=None,
        horizon=8,
        terminal=True,
        state_hash=f"final-{seed}",
        simulator_commit="commit",
        source=source,
        terminal_status="win" if value > 0 else "loss",
    )


def test_opposite_side_and_context_are_explicit() -> None:
    assert opposite_side("p1") == "p2"
    assert opposite_side("p2") == "p1"
    mapped = _mirror_mapping({"agent_side": "p1", "nested": {"x": 1}}, source_hash="abc", agent_side="p1")
    assert mapped == {
        "agent_side": "p2",
        "nested": {"x": 1},
        "mirrored": True,
        "mirror_of_source_state_hash": "abc",
        "original_agent_side": "p1",
        "opponent_side": "p1",
    }


def test_source_selection_is_stratified_and_deterministic() -> None:
    sources = [
        _source("a", "p1", "move"),
        _source("b", "p2", "move"),
        _source("c", "p1", "switch", True),
        _source("d", "p2", "switch", True),
    ]
    samples = [_sample(source, index, 1.0) for index, source in enumerate(sources)]
    selected = select_sources(samples, 4)
    assert [source.source_state_hash for source in selected] == ["a", "b", "c", "d"]
    assert [source.source_state_hash for source in select_sources(samples, 2)] == ["a", "b"]


def test_packet_uses_current_frame_for_stacked_tokens() -> None:
    source = _source("a", "p1", "move")
    source = replace(
        source,
        tokens=[[[1] * 25] * 13, [[2] * 25] * 13, [[3] * 25] * 13],
    )
    packet = _packet(source)
    assert packet["tokens"][0][0] == 3


def test_paired_comparison_keeps_outcome_and_seed_fields() -> None:
    source = _source("a", "p1", "move")
    original = _sample(source, 17, 1.0)
    mirrored_source = _source("mirror-a", "p2", "move")
    mirrored = _sample(mirrored_source, 17, 1.0)
    pair = _paired_comparison(original, mirrored)
    assert pair["prng_seed"] == 17
    assert pair["outcome_match"] is True
    assert pair["status_match"] is True
    assert pair["censor_match"] is True
    assert pair["seed_match"] is True
