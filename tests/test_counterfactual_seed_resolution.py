from __future__ import annotations

from scripts.run_counterfactual_seed_resolution import (
    POLICY_IDS,
    _common_candidate_groups,
    _curve_entry,
    _filter_seed_count,
    _future_seed,
    _select_sources,
)
from src.doubles.rl.state_fork_collector import CounterfactualCandidate, CounterfactualSource, ForkSample


def _source(source_hash: str, *, side: str = "p1", kind: str = "move", turn: int = 4, family: str = "family") -> CounterfactualSource:
    return CounterfactualSource(
        source_state_hash=source_hash,
        agent_side=side,
        source_state_id=f"{source_hash}:state",
        request_type=kind,
        force_switch=(kind == "forced_switch", False),
        snapshot={"turn": turn},
        team_provenance={"agent_family_id": family, "rollout_seed": 100},
    )


def _row(source: CounterfactualSource, policy: str, seed_index: int, action: tuple[int, int] = (7, 7)) -> ForkSample:
    candidate = CounterfactualCandidate(action[0], action[1], f"move {action[0]}")
    return ForkSample(
        source_state_hash=source.source_state_hash,
        action=candidate.to_dict(),
        return_value=1.0,
        prng_seed=_future_seed(source, seed_index),
        opponent_policy_id=policy,
        opponent_checkpoint=None,
        horizon=1,
        terminal=True,
        state_hash=f"state-{seed_index}",
        simulator_commit="commit",
        source=source,
        candidate=candidate,
    )


def test_common_surface_is_shared_by_continuation_policy() -> None:
    source = _source("source")
    rows = []
    for policy in POLICY_IDS:
        rows.extend([_row(source, policy, 0, (7, 7)), _row(source, policy, 0, (8, 8))])
    groups = _common_candidate_groups(rows, [source])
    assert set(groups[("source", POLICY_IDS[0])]) == {(7, 7, "move 7"), (8, 8, "move 8")}
    assert set(groups[("source", POLICY_IDS[1])]) == set(groups[("source", POLICY_IDS[0])])


def test_filter_seed_count_keeps_lowest_common_seed_keys() -> None:
    source = _source("source")
    rows = [_row(source, POLICY_IDS[0], index) for index in (3, 1, 2, 0)]
    filtered = _filter_seed_count(rows, 2)
    assert {tuple(_row.prng_seed) for _row in filtered} == {
        tuple(_future_seed(source, 0)),
        tuple(_future_seed(source, 1)),
    }


def test_source_selection_is_deterministic_and_covers_sides() -> None:
    sources = [
        _source("p1-move", side="p1", family="f1"),
        _source("p2-move", side="p2", family="f2"),
        _source("p1-switch", side="p1", kind="switch", family="f3"),
        _source("p2-switch", side="p2", kind="switch", family="f4"),
    ]
    rows = [_row(source, POLICY_IDS[0], 0) for source in sources]
    selected = _select_sources(rows, count=4, seed=7)
    assert [source.source_state_hash for source in selected] == [
        source.source_state_hash for source in _select_sources(rows, count=4, seed=7)
    ]
    assert {source.agent_side for source in selected} == {"p1", "p2"}


def test_adaptive_pair_curve_remains_rankable_when_other_actions_stop_at_16() -> None:
    source = _source("source")
    rows = []
    for seed_index in range(16):
        rows.extend(
            [
                _row(source, POLICY_IDS[0], seed_index, (7, 7)),
                _row(source, POLICY_IDS[0], seed_index, (8, 8)),
                # A third action models the full surface: it has only the
                # first 16 seeds and therefore cannot enter a 32-seed full
                # intersection.
            ]
        )
    pair_keys = [("source", POLICY_IDS[0], (7, 7, "move 7")), ("source", POLICY_IDS[0], (8, 8, "move 8"))]
    entry = _curve_entry(rows, 16, adaptive_pair_keys=pair_keys)
    assert entry["scope"] == "adaptive_top_runner_pairs"
    assert entry["adaptive_pair_analysis"]["summary"]["rankable_groups"] == 1
