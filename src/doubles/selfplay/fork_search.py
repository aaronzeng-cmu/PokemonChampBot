"""Pikapro-native one-turn matrix-game search on forked battles (training-time teacher prototype).

For a simultaneous move turn of ``side``: the policy's top-K joint commands (rows) against the
opponent policy's top-C replies (columns, from the opponent's own view), each pair resolved on
``chance_draws`` forks with independent seeds, leaves scored by the critic from ``side``'s view
(terminal leaves +-1), then the zero-sum matrix is solved with the same Bayesian solver as the
Showdown OTS search. Returns the search strategy over the rows and its value.

Unlike ``slot_v2_search`` this forks the true battle, so the opponent's hidden stat points (and,
without open team sheets, sets) shape the payoffs: a perfect-information teacher for training
targets, not a fair player. It runs inside pikapro with no Showdown process.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
import random
from typing import Any

import numpy as np
import torch

import pikapro as pk
import pikapro.rl as rl

from config.regulation import REGULATION
from src.doubles.planning.matrix_game import solve_bayesian_matrix_game
from src.doubles.selfplay.native_slot_policy import SlotObservation
from src.doubles.selfplay.public_status import PublicStatus


@dataclass(frozen=True)
class ForkSearchConfig:
    top_k_row: int = 6
    top_k_col: int = 3
    chance_draws: int = 2
    min_row_prob: float = 0.0
    worst_case_weight: float = 0.4  # alpha: 1 = minimax, 0 = best response to the opponent prior


class BattleSeat:
    """A pikapro battle plus each player's team, read the way a Showdown client reads it."""

    def __init__(self, battle: pk.Battle, teams: tuple[str, str], *, ots: bool, sheets: list[str] | None = None):
        self.battle = battle
        self.teams = teams
        self.ots = ots
        # Showdown shows the sheets once, at team preview: keep them for every later read and fork.
        self.sheets = sheets if sheets is not None else (list(battle.open_team_sheets()) if ots else [])

    def fork(self, seed: int | None = None) -> "BattleSeat":
        child = self.battle.fork(seed) if seed is not None else self.battle.fork()
        return BattleSeat(child, self.teams, ots=self.ots, sheets=self.sheets)

    def channel(self, side: int) -> Any:
        lines = list(self.battle.log(f"p{side + 1}", 0))
        if self.ots:
            at = next((i + 1 for i, ln in enumerate(lines) if ln.startswith("|teampreview")), len(lines))
            lines = lines[:at] + self.sheets + lines[at:]
        ch = rl.ChannelSession(REGULATION.doubles_format, masks="joint", username=f"p{side + 1}", team=self.teams[side])
        ch.feed_many(lines)
        ch.public_status = PublicStatus()
        for line in lines:
            ch.public_status.feed(line)
        ch.status_menu = []
        if not self.battle.over:
            request = self.battle.request_json(side)
            ch.feed("|request|" + request)
            ch.status_menu = json.loads(request).get("active", [])
        return ch

    def command(self, side: int, action: int) -> str:
        """Showdown choice text for a joint action index (a session answers one request, so read a fresh one)."""
        return str(self.channel(side).choice(int(action)))


class ForkSearcher:
    def __init__(self, model: torch.nn.Module, layout: SlotObservation, *, device: str,
                 config: ForkSearchConfig = ForkSearchConfig()):
        self.model, self.layout, self.device, self.cfg = model, layout, device, config

    @torch.inference_mode()
    def _forward(self, obs: list[np.ndarray], masks: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        logs, val = self.model(torch.as_tensor(np.stack(obs), device=self.device),
                               torch.as_tensor(np.stack(masks), device=self.device))
        return logs.exp().cpu().numpy(), val.cpu().numpy()

    def policy(self, seat: BattleSeat, side: int) -> tuple[Any, np.ndarray, float]:
        ch = seat.channel(side)
        probs, val = self._forward([self.layout.encode_channel(ch)], [ch.mask])
        return ch, probs[0], float(val[0])

    def search(self, seat: BattleSeat, side: int, rng: random.Random) -> dict[str, Any]:
        """Search ``side``'s current decision. ``searched`` is False on non-simultaneous or single-option turns."""
        cfg = self.cfg
        foe = 1 - side
        ch, probs, v0 = self.policy(seat, side)
        legal = np.flatnonzero(probs > 0)
        order = legal[np.argsort(-probs[legal])]
        out = {"channel": ch, "probs": probs, "policy_value": v0, "searched": False,
               "rows": [int(order[0])], "strategy": np.array([1.0]), "value": v0}
        b = seat.battle
        if (b.request_kind(side) != "move" or b.request_kind(foe) != "move" or len(order) < 2):
            return out
        rows = [int(a) for a in order[: cfg.top_k_row] if probs[a] >= cfg.min_row_prob] or [int(order[0])]
        if len(rows) < 2:
            return out
        fch, fprobs, _ = self.policy(seat, foe)
        flegal = np.flatnonzero(fprobs > 0)
        cols = [int(a) for a in flegal[np.argsort(-fprobs[flegal])][: cfg.top_k_col]]
        col_prior = np.array([fprobs[a] for a in cols], dtype=np.float64)
        col_prior /= col_prior.sum()
        row_cmds = [seat.command(side, a) for a in rows]
        col_cmds = [seat.command(foe, a) for a in cols]

        leaves, slots, terminal = [], [], {}
        for c in range(cfg.chance_draws):
            seed = rng.randrange(1 << 31)
            for i, rc in enumerate(row_cmds):
                for j, cc in enumerate(col_cmds):
                    child = seat.fork(seed)
                    # Showdown rejects a choice the requests could not show as illegal (a hidden Disable,
                    # trapping): score it as a loss for whoever tried it, so the solver avoids it.
                    try:
                        child.battle.submit(side, rc)
                    except ValueError:
                        terminal[(c, i, j)] = -1.0
                        continue
                    try:
                        child.battle.submit(foe, cc)
                    except ValueError:
                        terminal[(c, i, j)] = 1.0
                        continue
                    if child.battle.over:
                        w = child.battle.winner
                        terminal[(c, i, j)] = 0.0 if w is None else (1.0 if w == side else -1.0)
                        continue
                    lch = child.channel(side)
                    leaves.append((self.layout.encode_channel(lch), lch.mask if lch.needs_action else np.ones_like(lch.mask)))
                    slots.append((c, i, j))
        payoff = np.zeros((cfg.chance_draws, len(rows), len(cols)))
        for key, v in terminal.items():
            payoff[key] = v
        if leaves:
            _, vals = self._forward([o for o, _ in leaves], [m for _, m in leaves])
            for (c, i, j), v in zip(slots, vals):
                payoff[c, i, j] = float(v)
        matrix = payoff.mean(axis=0)
        sol = solve_bayesian_matrix_game([matrix], opponent_priors=[col_prior],
                                         worst_case_weight=cfg.worst_case_weight)
        strategy = np.asarray(sol.row_strategy, dtype=np.float64)
        out.update(searched=True, rows=rows, strategy=strategy, value=float(sol.value),
                   payoff=matrix, col_cmds=col_cmds, row_cmds=row_cmds)
        return out
