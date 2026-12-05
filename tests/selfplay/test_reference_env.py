"""P2 actor contracts and real pinned-engine integration. No optional skips."""
import copy
import json
import random
import subprocess

import pytest

from config.regulation import REGULATION
from config.settings import ROOT_DIR
from src.doubles.selfplay.actions import CODEC_SIZE, SemanticAction
from src.doubles.selfplay.contracts import ActorView
from src.doubles.selfplay.reference_env import ReferencePool

ENGINE = ROOT_DIR / "tmp/selfplay-p0-verification-06/engine"
RELEASE = ROOT_DIR / "tmp/selfplay-p1b-build-05"


@pytest.fixture(scope="module")
def teams():
    corpus = json.loads((RELEASE / "corpus-smoke.json").read_text(encoding="utf-8"))
    return [t["sets"] for t in corpus["teams"][:2]]


@pytest.fixture(scope="module")
def pool():
    with ReferencePool(ENGINE, ENGINE.parent / "engine.json") as backend:
        yield backend


@pytest.mark.parametrize("slot", [0, 1])
def test_all_codes_roundtrip_and_explicit_target_permutations(slot):
    for code in range(CODEC_SIZE):
        action = SemanticAction.decode(code, slot)
        assert action.encode() == code
        swapped = action.remap_slots(ally=(1, 0), foe=(1, 0))
        assert swapped.remap_slots(ally=(1, 0), foe=(1, 0)) == action
        assert swapped.actor_slot == 1 - slot
        if action.target > 0:
            assert swapped.target == 3 - action.target
        elif action.target < 0:
            assert swapped.target == -3 - action.target
        assert action.remap_roster((5, 4, 3, 2, 1, 0)).remap_roster((5, 4, 3, 2, 1, 0)) == action


@pytest.mark.parametrize("code", [-1, 147, 1.5, True])
def test_invalid_codes_fail(code):
    with pytest.raises(ValueError):
        SemanticAction.decode(code, 0)


def test_batch_independent_errors_are_not_silently_replayed(pool, teams):
    results = pool.batch([pool.reset_operation("batch-good", teams, [1, 2, 3, 4]),
                          {"op": "view", "id": "missing", "side": 0}])
    assert results[0]["ok"] and not results[1]["ok"]
    assert pool.view("batch-good", 0).request.data["phase"] == "preview"


@pytest.mark.parametrize("mode", ["cts", "ots"])
def test_actor_input_and_test_logits_unchanged_by_private_state(pool, teams, mode):
    env_id = "leak-" + mode
    views = pool.reset(env_id, teams, [1, 2, 3, 4], information_mode=mode)
    choices = [{"decision_id": v.request.data["decision_id"], "order": ["r0", "r1", "r2", "r3"]} for v in views]
    pool.step(env_id, choices)
    before = pool.view(env_id, 0)
    snap = pool.snapshot_trusted(env_id)
    mutated = copy.deepcopy(snap)
    hidden = mutated["battle"]["sides"][1]["pokemon"][2]
    hidden["hp"] = 1
    hidden["storedStats"]["spe"] += 400
    hidden["set"]["evs"]["hp"] = 0
    hidden["set"]["nature"] = "Serious"
    hidden["set"]["moves"] = ["Splash"]
    hidden["moveSlots"][0]["pp"] = 0
    # PRNG serialization format is an opaque trusted string; substitute another
    # valid seed without giving it to the actor.
    mutated["battle"]["prng"] = "9,8,7,6"
    pool.restore_trusted(env_id, mutated)
    after = pool.view(env_id, 0)
    assert before == after
    assert before.deterministic_test_logits() == after.deterministic_test_logits()
    assert "battle" not in before.observation.data
    assert "diagnostic_truth" not in before.observation.data
    assert before.observation.data["open_team_sheet"] is None if mode == "cts" else True
    pool.restore_trusted(env_id, snap)


def test_snapshot_errors_restore_and_advance_does_not_choose(pool, teams):
    pool.reset("restore", teams, [1, 2, 3, 4])
    initial = pool.snapshot_trusted("restore")
    pool.advance_until_decision("restore")
    assert pool.snapshot_trusted("restore") == initial
    with pytest.raises(ValueError, match="stale"):
        pool.step("restore", [{"decision_id": "stale", "order": []}, None])
    assert pool.snapshot_trusted("restore") == initial
    pool.restore_trusted("restore", initial)
    assert pool.snapshot_trusted("restore") == initial


def test_legacy_identity_snapshot_rejected_before_state_mutation(pool, teams):
    pool.reset("legacy-journal", teams, [1, 2, 3, 4])
    before = pool.snapshot_trusted("legacy-journal")
    legacy = copy.deepcopy(before)
    legacy["knowledge"][0]["schema"] = "player-knowledge-v1"
    with pytest.raises(ValueError, match="knowledge journal"):
        pool.restore_trusted("legacy-journal", legacy)
    assert pool.snapshot_trusted("legacy-journal") == before


def test_real_move_reveals_change_actor_input_and_logits(pool, teams):
    views = pool.reset("reveal", teams, [1, 2, 3, 4])
    pool.step("reveal", [{"decision_id": v.request.data["decision_id"], "order": ["r0", "r1", "r2", "r3"]} for v in views])
    before = pool.view("reveal", 0)
    assert not any(p["moves"] for p in before.observation.data["public"]["creatures"].values() if p["side"] == "foe")
    choices = []
    for side in (0, 1):
        r = pool.view("reveal", side).request.data
        pair = next(pair for pair in r["legal_pairs"] if all(
            next(a for a in r["slots"][i] if a["code"] == code)["kind"] == "move" for i, code in enumerate(pair)))
        choices.append({"decision_id": r["decision_id"], "codes": pair})
    pool.step("reveal", choices)
    after = pool.view("reveal", 0)
    assert any(p["moves"] for p in after.observation.data["public"]["creatures"].values() if p["side"] == "foe")
    assert before.deterministic_test_logits() != after.deterministic_test_logits()


def test_full_preview_to_terminal_both_perspectives_and_terminal_reward(pool, teams):
    views = pool.reset("full-game", teams, [31, 2, 3, 4])
    rng = random.Random(4401)
    total_rewards = [0, 0]
    phases = set()
    for _ in range(400):
        phases.update(v.request.data["phase"] for v in views)
        if all(v.request.data["phase"] == "terminal" for v in views):
            break
        result = pool.step("full-game", [v.request.choose(rng) for v in views])
        views = [ActorView.from_json(v) for v in result["views"]]
        total_rewards = [a + b for a, b in zip(total_rewards, result["rewards"])]
        if not all(v.request.data["phase"] == "terminal" for v in views):
            assert result["rewards"] == [0, 0]
    else:
        pytest.fail("Bounded full-game diagnostic did not reach terminal")
    assert {"preview", "move", "replacement", "terminal"} <= phases
    assert total_rewards[0] == -total_rewards[1]
    assert views[0].observation.data["terminal"]["outcome"] in ("win", "loss", "tie")
    assert sum(total_rewards) == 0
    snap = pool.snapshot_trusted("full-game")
    assert snap["counts"]["completed_turns"] > 0
    assert snap["counts"]["actor_decisions"] >= snap["counts"]["boundaries"]
    with pytest.raises(ValueError, match="terminal"):
        pool.step("full-game", [None, None])
    assert pool.snapshot_trusted("full-game") == snap


def test_python_complete_turn_real_pivot_and_policy_error_rollback(pool, teams):
    training = json.loads((RELEASE / "corpus-train.json").read_text(encoding="utf-8"))
    sets = next(t["sets"] for t in training["teams"] if any("uturn" in s["moves"] for s in t["sets"]))
    index = next(i for i, s in enumerate(sets) if "uturn" in s["moves"])
    ordered = [sets[index], *sets[:index], *sets[index + 1:]]
    views = pool.reset("full-turn", [ordered, teams[1]], [1, 2, 3, 4])
    pool.step("full-turn", [{"decision_id": v.request.data["decision_id"], "order": ["r0", "r1", "r2", "r3"]} for v in views])
    root = pool.snapshot_trusted("full-turn")
    root["battle"]["sides"][0]["pokemon"][0]["storedStats"]["spe"] = 9999
    for side in root["battle"]["sides"]:
        for p in side["pokemon"]:
            p["hp"] = p["maxhp"] = 9999
    views = pool.restore_trusted("full-turn", root)
    choices = []
    for side, view in enumerate(views):
        r = view.request.data
        def allowed(pair):
            actions = [next(a for a in r["slots"][i] if a["code"] == c) for i, c in enumerate(pair)]
            return all(a["kind"] == "move" and a["mechanic"] == "none" for a in actions) and (side == 1 or actions[0]["move_id"] == "uturn")
        choices.append({"decision_id": r["decision_id"], "codes": next(p for p in r["legal_pairs"] if allowed(p))})
    def failing_policy(*_):
        raise RuntimeError("fixture policy error")
    with pytest.raises(RuntimeError, match="fixture policy error"):
        pool.resolve_complete_turn("full-turn", choices, failing_policy, policy_id="throws-v1")
    assert pool.snapshot_trusted("full-turn") == root
    result = pool.resolve_complete_turn("full-turn", choices, lambda v, _: v.request.choose(random.Random(71)), policy_id="fixture-uniform-v1")
    assert result["accepted"] and result["completed_turns"] == 1
    assert result["continuation"] and result["continuation"][0]["phases"] == ["pivot", "wait"]
    assert result["views"][0]["observation"]["turn"] == 2


def test_recorded_adversarial_node_fixtures(tmp_path, teams):
    training = json.loads((RELEASE / "corpus-train.json").read_text(encoding="utf-8"))
    pivot = next(t for t in training["teams"] if any("uturn" in s["moves"] for s in t["sets"]))
    sets = pivot["sets"]
    index = next(i for i, s in enumerate(sets) if "uturn" in s["moves"])
    sets = [sets[index], *sets[:index], *sets[index + 1:]]
    config = {"format_id": REGULATION.doubles_format, "teams": teams, "seed": [1, 2, 3, 4], "pivot_teams": [sets, teams[1]]}
    source, target = tmp_path / "input.json", tmp_path / "fixtures.json"
    source.write_text(json.dumps(config), encoding="utf-8")
    run = subprocess.run(["node", str(ROOT_DIR / "scripts/selfplay_reference_checks.js"), str(ENGINE), str(source), str(target)],
                         capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr
    report = json.loads(target.read_text(encoding="utf-8"))
    assert report["count"] >= 12
    names = {f["name"] for f in report["fixtures"]}
    assert {"pivot-before-later-queued-move", "actual-spread-double-ko", "terminal-during-residual", "trapping-private-request-correction"} <= names
