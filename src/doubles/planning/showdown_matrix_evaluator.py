"""Reference transition adapter for offline matrix-search experiments.

Uses the existing local Showdown bridge. It is deliberately not a fast training
backend. Full simulator snapshots stay on this side of an explicit observation
projector; the value callback never receives the raw snapshot by default.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from src.doubles.planning.simultaneous_search import EvaluationJob
from src.doubles.rl.state_fork_collector import ShowdownBattleBridge


class ShowdownMatrixEvaluator:
    """Restore/step/evaluate ordinary move turns; reject unsupported boundaries.

``project_observation(state, root_side)`` must implement the model's knowledge
contract, including public history. It must mask unrevealed opposing sets/stats.
An identity projector is appropriate only for explicit perfect-information
experiments. There is no default critic: callers must supply one and record its
checkpoint/feature contract. Terminal values are exact wins=1/ties=0/losses=-1.

Pivot/forced-replacement boundaries require extra decisions; this initial
adapter rejects them instead of silently picking a replacement or presenting
an unfinished turn as a next-turn value. Use a dedicated idle bridge; calls
are synchronous and not safe to interleave with other bridge users.
"""

    def __init__(
        self,
        bridge: ShowdownBattleBridge,
        *,
        root_side: str,
        project_observation: Callable[[Any, str], Any],
        evaluate_observations: Callable[[Sequence[Any]], Sequence[float]],
    ) -> None:
        if root_side not in {"p1", "p2"}:
            raise ValueError("root_side must be p1 or p2")
        self.bridge = bridge
        self.root_side = root_side
        self.project = project_observation
        self.evaluate = evaluate_observations

    def __call__(self, jobs: Sequence[EvaluationJob]) -> list[float]:
        original = self.bridge.snapshot()["state"]
        values = [0.0] * len(jobs)
        observations, positions = [], []
        try:
            for index, job in enumerate(jobs):
                self.bridge.restore(job.world.state)
                before = self.bridge.request()
                if before["summary"]["ended"] or before["summary"]["requestState"] != "move":
                    raise ValueError("matrix root must be a nonterminal ordinary move request")
                if any(side["requestState"] != "move" for side in before["sides"] if side):
                    raise ValueError("both sides must choose simultaneously at the root")
                self.bridge.reseed(job.seed)
                choices = {self.root_side: job.our_action, "p2" if self.root_side == "p1" else "p1": job.opponent_action}
                for side in ("p1", "p2"):
                    response = self.bridge.choose(side, str(choices[side]))
                    if not response["accepted"]:
                        raise ValueError(f"illegal matrix action for {side}: {response.get('choice_errors')}")
                after = self.bridge.snapshot()
                summary = after["summary"]
                if summary["ended"]:
                    winner = summary["winner"]
                    names = {side["id"]: side["name"] for side in summary["sides"] if side}
                    if not winner:
                        values[index] = 0.0
                    elif winner == names[self.root_side]:
                        values[index] = 1.0
                    elif winner in names.values():
                        values[index] = -1.0
                    else:
                        raise ValueError("unrecognized terminal winner")
                else:
                    if summary["turn"] != before["summary"]["turn"] + 1 or summary["requestState"] != "move":
                        raise ValueError("unfinished turn/replacement boundary needs a continuation policy")
                    observations.append(self.project(after["state"], self.root_side))
                    positions.append(index)
            if observations:
                estimates = np.asarray(self.evaluate(tuple(observations)), dtype=np.float64)
                if estimates.shape != (len(observations),) or not np.isfinite(estimates).all() or np.any(np.abs(estimates) > 1):
                    raise ValueError("critic must return finite root values in [-1,1]")
                for index, value in zip(positions, estimates, strict=True):
                    values[index] = float(value)
            return values
        finally:
            self.bridge.restore(original)
