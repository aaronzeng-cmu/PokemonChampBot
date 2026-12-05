"""Actor-visible reference request corrections, separate from native admission.

A rejected command can reveal a hidden disable/trap. This is a zero-reward
information boundary for that player. The other player's sampled command stays
held until the atomic battle step commits; it is never resampled or credited
twice. The simulator still decides legality from its own unchanged request.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
import json
import math

from scripts.check_selfplay_runtime import ReferenceAdapter
from .batched_rollout import actor_hash
from .experiment_population import RoleSession
from .restricted_capability import require
from .restricted_collector import PolicyDecision
from .training_adapter import StepResult

CONTRACT = {
    "schema": "reference-request-correction-v1",
    "scope": "reference-only; native admission unchanged",
    "corrected_player": "zero-reward information decision, retained in its on-policy stream",
    "other_player": "hold original decision and RNG; no duplicate trajectory credit",
    "clock": "one actor/control boundary per correction; no completed simulator turn",
    "audit": "replay every complete corrected game's full committed history against reference",
    "fallback": False,
}


@dataclass(frozen=True)
class CorrectedStep(StepResult):
    correction_side: int | None = None


class CorrectionAdapter(ReferenceAdapter):
    def step(self, index, choices):
        before = self.actors[index]
        wire = []
        require(type(choices) is list and len(choices) == 2, "Two reference choices required")
        for side, (actor, choice) in enumerate(zip(before, choices, strict=True)):
            count = len(actor.preview_orders if actor.phase == "preview" else actor.pairs)
            if not count:
                require(choice is None, "Waiting reference player supplied a choice")
                wire.append(None)
                continue
            require(choice is not None and choice.ticket == self.tokens[index]
                and type(choice.side) is int and choice.side == side
                and choice.phase == actor.phase and choice.revision == actor.revision
                and type(choice.candidate) is int and 0 <= choice.candidate < count,
                "Stale/wrong-side/invalid reference choice")
            value = {"decision_id": str(actor.revision)}
            if actor.phase == "preview":
                value["order"] = ["r"+str(i) for i in actor.preview_orders[choice.candidate].tolist()]
            else:
                value["codes"] = actor.pairs[choice.candidate].tolist()
            wire.append(value)
        result = self.pool.step(self.ids[index], wire)
        require(type(result.get("accepted")) is bool, "Malformed reference acceptance")
        views = self._read(index, result["views"])
        if result["accepted"]:
            terminal = all(v.actor.phase == "terminal" for v in views)
            return StepResult(views, tuple(result["rewards"]), terminal, False,
                              "battle-ended" if terminal else None)
        rejection = result.get("rejection", {})
        side = rejection.get("side")
        require(type(side) is int and side in (0, 1) and choices[side] is not None
            and result["rewards"] == [0, 0] and result["completed_turns"] == 0,
            "Invalid reference correction result")
        require(views[1-side].actor.as_json() == before[1-side].as_json()
            and views[side].actor.revision == before[side].revision + 1
            and views[side].actor.phase == before[side].phase == "move",
            "Correction changed another player's actor or battle phase")
        old, new = before[side].as_json(), views[side].actor.as_json()
        old["revision"] = new["revision"]
        old_context = json.loads(bytes(old["observation"]["context"]))
        new_context = json.loads(bytes(new["observation"]["context"]))
        old_menu, new_menu = old_context.pop("own_menu"), new_context.pop("own_menu")
        old["observation"].pop("context"); new["observation"].pop("context")
        # Only the affected own menu/action support may change. Neither a
        # hidden battle lookup nor another player's correction reaches actors.
        old.pop("pairs"); new.pop("pairs")
        require(old == new and old_context == new_context and old_menu != new_menu,
                "Correction changed battle information or failed to correct the own menu")
        return CorrectedStep(views, (0, 0), False, False, None, correction_side=side)


class CorrectionSession(RoleSession):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.held = [None, None]
        self.failed_attempt = None

    def requests(self):
        return [((self.spec["id"], side), view.actor)
                for side, view in enumerate(self.views)
                if view.action_count and self.held[side] is None]

    def staged_decisions(self, selected):
        return [self.held[side] if self.held[side] is not None
                else selected.get((self.spec["id"], side)) for side in range(2)]

    def advance(self, decisions):
        require(self.game is None and type(decisions) is list and len(decisions) == 2,
                "Live corrected session and two decisions required")
        choices = []
        for side, (view, decision) in enumerate(zip(self.views, decisions, strict=True)):
            if self.held[side] is not None:
                require(decision == self.held[side], "Held opponent decision was resampled")
            if not view.action_count:
                require(decision is None, "Waiting side submitted a decision")
                choices.append(None)
            else:
                require(type(decision) is PolicyDecision and type(decision.candidate) is int
                    and math.isfinite(decision.log_probability) and decision.log_probability <= 0
                    and math.isfinite(decision.value) and -1 <= decision.value <= 1
                    and decision.version == self.version[side], "Wrong side behavior version")
                choices.append(view.select(decision.candidate))
        before = [actor_hash(v.actor) for v in self.views]
        self.failed_attempt = {'before': before, 'decisions': [
            None if d is None else asdict(d) for d in decisions]}
        try:
            result = self.pool.step(self.index, choices)
        except BaseException:
            self.failed_attempt = {"before": before, "decisions": [
                None if d is None else asdict(d) for d in decisions]}
            raise
        correction = getattr(result, "correction_side", None)
        require(correction is None or type(correction) is int and correction in (0, 1),
                "Unknown correction player")
        if correction is not None:
            require(result.rewards == (0, 0) and not result.terminated and not result.truncated
                and result.views[1-correction].actor.as_json() == self.views[1-correction].actor.as_json()
                and result.views[correction].actor.revision == self.views[correction].actor.revision+1,
                "Nontransactional request correction")
            require(len(self.history)+1 < self.maximum_boundaries,
                    "Request correction reached collector control-boundary cap")
        for side, (view, decision) in enumerate(zip(self.views, decisions, strict=True)):
            if decision is not None and (correction is None or side == correction):
                self._finish(side, view)
                self.pending[side] = {"episode": f'game-{self.spec["id"]}', "side": side,
                    "boundary": len(self.history), "actor": view.actor.as_json(),
                    "candidate": decision.candidate, "old_log_probability": decision.log_probability,
                    "old_value": decision.value, "policy_version": decision.version, "phase": view.actor.phase}
                if correction is not None:
                    self.pending[side]["request_correction"] = True
                self.decisions += 1
        self.views = result.views
        require(result.terminated or (result.rewards == (0, 0) and not result.truncated),
                "Unexpected corrected reference outcome")
        if correction is not None:
            self._finish(correction, self.views[correction])
            self.held = [decisions[s] if s != correction else None for s in range(2)]
        else:
            self.held = [None, None]
        cutoff = not result.terminated and len(self.history)+1 == self.maximum_boundaries
        if cutoff:
            result = self.pool.administrative_cutoff(self.index, "collector-boundary-cap")
            self.views = result.views
        record = {"decisions": [asdict(d) if d is not None else None for d in decisions],
            "before": before, "after": [actor_hash(v.actor) for v in self.views],
            "rewards": list(result.rewards), "terminated": result.terminated, "truncated": result.truncated}
        if correction is not None:
            record["correction_side"] = correction
        self.history.append(record)
        if result.terminated or result.truncated:
            for side in range(2):
                self._finish(side, self.views[side], result.rewards[side], result.terminated, result.truncated)
            self.game = {"complete": result.terminated, "terminated": result.terminated,
                "truncated": result.truncated, "boundaries": len(self.history),
                "actor_decisions": self.decisions, "trajectories": self.trajectories,
                "rewards": list(result.rewards), "terminal_reason": result.terminal_reason, "owned_snapshots": 0}
            if result.truncated:
                self.game["cutoff_reason"] = result.cutoff_reason
            if any("correction_side" in h for h in self.history):
                self.game["reference_corrections"] = {"schema": CONTRACT["schema"], "history": self.history}
        self.failed_attempt = None
        return record

    def state(self):
        result = super().state()
        if self.failed_attempt is not None:
            result["failed_attempt"] = self.failed_attempt
        return result

    @classmethod
    def recover(cls, pool, index, state):
        require("failed_attempt" not in state, "Failed attempts are evidence, not resumable checkpoints")
        return super().recover(pool, index, state)


def information_correction(t):
    old, new = t['actor'], t['next_actor']
    if (old['phase'] != 'move' or new['phase'] != 'move'
            or new['revision'] != old['revision']+1
            or old['observation']['field'] != new['observation']['field']):
        return False
    a, b = dict(old), dict(new)
    a.pop('revision'); b.pop('revision'); a.pop('pairs'); b.pop('pairs')
    a['observation'], b['observation'] = dict(a['observation']), dict(b['observation'])
    x = json.loads(bytes(a['observation'].pop('context')))
    y = json.loads(bytes(b['observation'].pop('context')))
    menu_x, menu_y = x.pop('own_menu'), y.pop('own_menu')
    return a == b and x == y and menu_x != menu_y


def validate_corrections(game):
    flagged = [(side, t) for side, stream in enumerate(game["trajectories"])
               for t in stream if "request_correction" in t]
    trace = game.get("reference_corrections")
    observed = sorted((t['boundary'], side) for side, stream in enumerate(game['trajectories'])
                      for t in stream if information_correction(t))
    require(observed == sorted((t['boundary'], side) for side, t in flagged),
            'Unlabelled or fabricated request information boundary')
    if trace is None:
        require(not flagged, "Correction sample lost its reference trace")
        return 0
    require(type(trace) is dict and set(trace) == {"schema", "history"}
        and trace["schema"] == CONTRACT["schema"] and len(trace["history"]) == game["boundaries"],
        "Malformed correction history")
    events = [(i, h["correction_side"]) for i, h in enumerate(trace["history"]) if "correction_side" in h]
    require(events and all(type(side) is int and side in (0, 1) for _, side in events),
            "Empty or invalid correction history")
    require(sorted((t["boundary"], side) for side, t in flagged) == events
        and all(t["request_correction"] is True and t["reward"] == 0 and not t["terminated"]
                for _, t in flagged), "Correction player/clock/zero reward changed")
    held = [None, None]
    samples = {(t["boundary"], s): t for s, stream in enumerate(game["trajectories"]) for t in stream}
    for i, h in enumerate(trace["history"]):
        require(i == 0 or h["before"] == trace["history"][i-1]["after"], "Correction history actor chain changed")
        side = h.get("correction_side")
        for s, d in enumerate(h["decisions"]):
            if held[s] is not None:
                require(d == held[s], "Held opponent decision changed in stored history")
            if d is not None and (side is None or s == side):
                t = samples.get((i, s))
                require(t is not None and actor_hash_from_json(t["actor"]) == h["before"][s]
                    and (t["candidate"], t["old_log_probability"], t["old_value"], t["policy_version"]) ==
                        (d["candidate"], d["log_probability"], d["value"], d["version"]),
                        "Correction history/trajectory decision changed")
            else:
                require((i, s) not in samples, "Uncommitted opponent decision received trajectory credit")
        if side is not None:
            require(h["rewards"] == [0, 0] and not h["terminated"] and not h["truncated"]
                and h["before"][1-side] == h["after"][1-side], "Correction advanced battle/opponent state")
            held = [d if s != side else None for s, d in enumerate(h["decisions"])]
        else:
            held = [None, None]
    require(held == [None, None], "Complete game ends with held choices")
    return len(events)


def actor_hash_from_json(value):
    from .smoke_model import from_json
    return actor_hash(from_json(value))


def audit_corrections(m, purpose, rows, games):
    """Replay every corrected game, including both actors and the exact hold law."""
    targets = [(row, game) for row, game in zip(rows, games, strict=True) if validate_corrections(game)]
    counts = {"games": 0, "corrections": 0, "boundaries": 0}
    if not targets:
        return counts
    from .diverse_scope import SplitCorpus
    build = json.loads(Path(m["build"]["path"]).read_text())
    cb = m["pool"]["corpora"][purpose]
    corpus = SplitCorpus(cb["path"], cb["sha256"], build["engine"]["tree_sha256"], purpose)
    ids = m["pool"]["selected"][purpose]
    def validate(ids_, mode):
        require(mode in ("cts", "ots") and all(t in ids for t in ids_), "Correction replay crosses split")
    scope = SimpleNamespace(_corpus=corpus, build_path=Path(m["build"]["path"]), validate_reset=validate)
    adapter = CorrectionAdapter(scope)
    try:
        for row, game in targets:
            history = game["reference_corrections"]["history"]
            versions = [next(t["policy_version"] for t in stream) for stream in game["trajectories"]]
            state = {"schema": "committed-native-session-v1", "spec": row,
                "team_ids": [ids[t] for t in row["teams"]], "version": versions,
                "maximum_boundaries": m["design"]["maximum_boundaries"], "training": False, "history": history}
            session = CorrectionSession.recover(adapter, 0, state)
            require(session.game == game, "Corrected game differs from raw reference replay")
            counts["games"] += 1
            counts["corrections"] += validate_corrections(game)
            counts["boundaries"] += game["boundaries"]
    finally:
        adapter.close()
    return counts

