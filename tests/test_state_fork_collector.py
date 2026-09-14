from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from src.doubles.rl.state_fork_collector import (
    CounterfactualCandidate,
    CounterfactualSource,
    ForkSample,
    RolloutResult,
    ShowdownBattleBridge,
    ShowdownForkBackend,
    StateForkCollector,
    aggregate_rollouts,
    assert_artifact_simulator_pin,
    battle_group_kfold,
    battle_group_split,
    legality_mask_hash,
    load_jsonl,
    source_state_split,
    stable_state_hash,
    write_jsonl,
    SimulatorPin,
)
from config.settings import BATTLE_FORMAT, TEAM_PATH


class _FakeBackend:
    def __init__(self) -> None:
        self.state = {"turn": 3, "hp": 100}
        self.restores: list[dict] = []

    def snapshot(self):
        return dict(self.state)

    def restore(self, snapshot):
        self.state = dict(snapshot)
        self.restores.append(dict(snapshot))

    def state_hash(self, snapshot=None):
        return stable_state_hash(self.state if snapshot is None else snapshot)

    def rollout(self, action, *, agent_side, agent_policy, opponent_policy, horizon, prng_seed):
        del agent_side, agent_policy, opponent_policy
        self.state["turn"] += 1
        if isinstance(action, str):
            action = 1
        self.state["hp"] -= int(action)
        return RolloutResult(
            return_value=float(action),
            final_state_hash=self.state_hash(),
            prng_seed=prng_seed,
            horizon=min(1, horizon),
            terminal=True,
        )


def test_collector_restores_source_between_sibling_actions() -> None:
    backend = _FakeBackend()
    collector = StateForkCollector(backend, simulator_commit="sim-1")
    samples = collector.collect(
        [1, 4],
        agent_side="p1",
        opponent_policy_id="fixed",
        opponent_checkpoint=None,
        opponent_policy=lambda _request: "pass",
        horizon=4,
    )
    assert [sample.return_value for sample in samples] == [1.0, 4.0]
    assert samples[0].source_state_hash == samples[1].source_state_hash
    assert backend.state == {"turn": 3, "hp": 100}
    # One restore before each rollout and one final restore after the fork.
    assert len(backend.restores) == 3


def test_candidate_record_keeps_canonical_ids_and_showdown_choice() -> None:
    candidate = CounterfactualCandidate(4, 17, "move 1 +1, move 2 +1")
    assert candidate.action_pair == (4, 17)
    assert candidate.to_dict()["choice"].startswith("move 1")
    assert CounterfactualCandidate.from_dict(candidate.to_dict()) == candidate


def test_collector_repeats_common_seeds_and_serializes_source(tmp_path: Path) -> None:
    backend = _FakeBackend()
    source = CounterfactualSource(
        source_state_hash=backend.state_hash(backend.snapshot()),
        agent_side="p1",
        battle_id="battle-1",
        tokens=[[1, 2]],
        mask_slot0=[True] * 107,
        mask_slot1=[True] * 107,
        roster_species=("pikachu",),
        snapshot=backend.snapshot(),
    )
    collector = StateForkCollector(backend, simulator_commit="sim-1", simulator_dist_sha256="a" * 64)
    rows = collector.collect(
        [CounterfactualCandidate(1, 2, "move 1 +1, move 1 +1")],
        agent_side="p1",
        opponent_policy_id="fixed",
        opponent_checkpoint=None,
        opponent_policy=lambda _request: "pass",
        horizon=2,
        prng_seeds=[[1], [2]],
        source=source,
        strict_candidates=True,
    )
    assert len(rows) == 2
    assert all(row.candidate is not None for row in rows)
    assert {tuple(row.prng_seed) for row in rows} == {(1,), (2,)}
    path = tmp_path / "forks.jsonl"
    assert write_jsonl(path, rows) == 2
    loaded = load_jsonl(path)
    assert loaded[0].source is not None
    assert loaded[0].source.battle_id == "battle-1"


def test_fork_round_trip_preserves_scheduler_team_provenance() -> None:
    provenance = {
        "agent_side": "p2",
        "agent_team_id": "team-b",
        "agent_family_id": "family-b",
        "opponent_team_id": "team-a",
        "opponent_family_id": "family-a",
    }
    source = CounterfactualSource(
        source_state_hash="state-provenance",
        agent_side="p2",
        tokens=[[0]],
        mask_slot0=[True],
        mask_slot1=[True],
        team_provenance=provenance,
    )
    sample = ForkSample(
        "state-provenance",
        {"slot0": 1, "slot1": 2, "choice": "move 1, move 1"},
        1.0,
        [7],
        "opponent",
        None,
        1,
        True,
        "final",
        "sim",
        source=source,
        candidate=CounterfactualCandidate(1, 2, "move 1, move 1"),
        team_provenance=provenance,
    )
    loaded = ForkSample.from_dict(sample.as_dict())
    assert loaded.team_provenance == provenance
    assert loaded.source is not None
    assert loaded.source.team_provenance == provenance


def test_source_round_trip_preserves_coverage_strata() -> None:
    source = CounterfactualSource(
        source_state_hash="state-strata",
        agent_side="p1",
        tokens=[[0]],
        mask_slot0=[True],
        mask_slot1=[True],
        coverage_strata=("endgame", "phase_early", "ordinary", "endgame"),
    )
    loaded = CounterfactualSource.from_dict(source.to_dict())
    assert loaded.coverage_strata == ("endgame", "ordinary", "phase_early")


def test_aggregate_rollouts_excludes_censored_and_keeps_constant_action_labels() -> None:
    source_hash = "source"
    candidate = CounterfactualCandidate(1, 2, "a")
    rows = [
        ForkSample(source_hash, candidate.to_dict(), 1.0, [1], "fixed", None, 2, True, "x", "sim", candidate=candidate),
        ForkSample(source_hash, candidate.to_dict(), None, [2], "fixed", None, 2, False, "y", "sim", candidate=candidate, censored=True),
    ]
    grouped = aggregate_rollouts(rows)
    assert len(grouped) == 1
    assert grouped[0]["return_mean"] == 1.0
    assert grouped[0]["censored_count"] == 1
    assert grouped[0]["rankable"] is True
    assert len(legality_mask_hash([True, False], [False, True])) == 64


def test_aggregate_rollouts_can_separate_opponent_policy_arms() -> None:
    candidate = CounterfactualCandidate(1, 2, "a")
    rows = [
        ForkSample("source", candidate.to_dict(), 1.0, [1], "v3a", None, 2, True, "a", "sim", candidate=candidate),
        ForkSample("source", candidate.to_dict(), 0.0, [1], "max-damage", None, 2, True, "b", "sim", candidate=candidate),
    ]
    grouped = aggregate_rollouts(rows, group_by_opponent_policy=True)
    assert len(grouped) == 2
    assert {row["opponent_policy_id"] for row in grouped} == {"v3a", "max-damage"}


def test_artifact_pin_rejects_generated_build_mismatch() -> None:
    sample = ForkSample("source", "action", 1.0, [1], "fixed", None, 1, True, "final", "commit", simulator_dist_sha256="b" * 64)
    pin = SimulatorPin("repo", "commit", "1", "format", dist_sha256="a" * 64)
    with pytest.raises(ValueError, match="generated-build hash mismatch"):
        assert_artifact_simulator_pin([sample], pin)


def test_source_state_split_keeps_sibling_actions_together() -> None:
    samples = [
        ForkSample("a", "move 1", 0.0, [1], "fixed", None, 2, False, "a1", "sim"),
        ForkSample("a", "move 2", 1.0, [1], "fixed", None, 2, False, "a2", "sim"),
        ForkSample("b", "move 1", 0.0, [2], "fixed", None, 2, False, "b1", "sim"),
    ]
    split = source_state_split(samples, validation_fraction=0.5, seed=17)
    locations = {
        source: name
        for name, rows in split.items()
        for source in {row.source_state_hash for row in rows}
    }
    assert locations["a"] in {"train", "validation"}
    assert locations["b"] in {"train", "validation"}
    assert all(row.source_state_hash == "a" for row in split[locations["a"]] if row.source_state_hash == "a")
    assert sum(row.source_state_hash == "a" for row in split[locations["a"]]) == 2


def test_battle_group_split_keeps_neighboring_states_together() -> None:
    samples = []
    for battle, source_hash in (("battle-a", "state-a1"), ("battle-a", "state-a2"), ("battle-b", "state-b1")):
        source = CounterfactualSource(
            source_state_hash=source_hash,
            battle_id=battle,
            tokens=[[1, 2]],
            mask_slot0=[True] * 107,
            mask_slot1=[True] * 107,
        )
        samples.append(
            ForkSample(
                source_state_hash=source_hash,
                action="move",
                return_value=1.0,
                prng_seed=[1],
                opponent_policy_id="fixed",
                opponent_checkpoint=None,
                horizon=1,
                terminal=True,
                state_hash=source_hash,
                simulator_commit="sim",
                source=source,
            )
        )
    split = battle_group_split(samples, validation_fraction=0.5, seed=7)
    train_battles = set(split["train_battles"])
    validation_battles = set(split["validation_battles"])
    assert not train_battles & validation_battles
    assert {"battle_id:battle-a", "battle_id:battle-b"} == train_battles | validation_battles
    locations = {
        sample.source_state_hash: (
            "validation" if sample in split["validation"] else "train"
        )
        for sample in samples
    }
    assert locations["state-a1"] == locations["state-a2"]


def test_battle_group_kfold_has_no_battle_overlap() -> None:
    samples = []
    for index in range(5):
        source_hash = f"state-{index}"
        source = CounterfactualSource(
            source_state_hash=source_hash,
            battle_id=f"battle-{index}",
            tokens=[[1, 2]],
            mask_slot0=[True] * 107,
            mask_slot1=[True] * 107,
        )
        samples.append(
            ForkSample(
                source_state_hash=source_hash,
                action="move",
                return_value=1.0,
                prng_seed=[index],
                opponent_policy_id="fixed",
                opponent_checkpoint=None,
                horizon=1,
                terminal=True,
                state_hash=source_hash,
                simulator_commit="sim",
                source=source,
            )
        )
    folds = battle_group_kfold(samples, n_splits=5, seed=3)
    assert len(folds) == 5
    assert all(not (set(fold["train_battles"]) & set(fold["validation_battles"])) for fold in folds)
    assert {
        battle
        for fold in folds
        for battle in fold["validation_battles"]
    } == {f"battle_id:battle-{index}" for index in range(5)}


def test_stable_state_hash_is_key_order_independent() -> None:
    assert stable_state_hash({"b": 2, "a": 1}) == stable_state_hash({"a": 1, "b": 2})


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is required for Showdown parity")
def test_showdown_snapshot_roundtrip_parity() -> None:
    root = Path(__file__).resolve().parents[2] / "pokemon-showdown"
    if not (root / "dist" / "sim" / "index.js").is_file():
        pytest.skip("local Showdown checkout is not built")
    team = TEAM_PATH.read_text()
    with ShowdownBattleBridge(simulator_root=root) as bridge:
        bridge.create(
            {
                "formatid": BATTLE_FORMAT,
                "seed": [1, 2, 3, 4],
                "p1": {"name": "A", "team": team},
                "p2": {"name": "B", "team": team},
            }
        )
        assert bridge.roundtrip()["equal"] is True
        backend = ShowdownForkBackend(bridge)
        assert backend.state_hash(backend.snapshot())
        bridge.choose("p1", "team 1234")
        bridge.choose("p2", "team 1234")
        outcome = backend.rollout(
            "move 1 +1, move 1 +1",
            agent_side="p1",
            agent_policy=None,
            opponent_policy=lambda _request: "move 1 +1, move 1 +1",
            horizon=1,
            prng_seed=[9, 8, 7, 6],
        )
        assert outcome.prng_seed == [9, 8, 7, 6]
        assert outcome.censored is True
        assert outcome.return_value is None


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is required for Showdown max-damage parity")
def test_showdown_native_max_damage_choice_is_read_only() -> None:
    root = Path(__file__).resolve().parents[2] / "pokemon-showdown"
    if not (root / "dist" / "sim" / "index.js").is_file():
        pytest.skip("local Showdown checkout is not built")
    team = TEAM_PATH.read_text()
    with ShowdownBattleBridge(simulator_root=root) as bridge:
        bridge.create(
            {
                "formatid": BATTLE_FORMAT,
                "seed": [5, 6, 7, 8],
                "p1": {"name": "A", "team": team},
                "p2": {"name": "B", "team": team},
            }
        )
        bridge.choose("p1", "team 1234")
        bridge.choose("p2", "team 1234")
        before = bridge.snapshot()["state_hash"]
        result = bridge.max_damage_choice("p1")
        after = bridge.snapshot()["state_hash"]
        assert result["contract"] == "showdown_max_damage_v1"
        assert result["choice"]
        assert before == after
