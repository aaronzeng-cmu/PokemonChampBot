"""Random baseline opponent with legal VGC team preview."""

from __future__ import annotations

import random

import numpy as np
from poke_env.battle.double_battle import DoubleBattle
from poke_env.player.battle_order import BattleOrder, DefaultBattleOrder
from poke_env.player.baselines import RandomPlayer

from src.doubles.battle.action_space import enumerate_legal_combos
from src.doubles.teams.teampreview import random_teampreview_command


class VGCRandomPlayer(RandomPlayer):
    """RandomPlayer with random legal bring-4 / lead preview per battle."""

    def __init__(self, *args, random_seed: int | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self._rng = random.Random(random_seed)

    def teampreview(self, battle: DoubleBattle) -> str:
        return random_teampreview_command(battle, rng=self._rng)

    def choose_move(self, battle: DoubleBattle) -> BattleOrder:
        if battle.wait:
            return DefaultBattleOrder()
        try:
            combos = enumerate_legal_combos(battle)
        except Exception:
            return DefaultBattleOrder()
        if not combos:
            return DefaultBattleOrder()
        combo = combos[self._rng.randrange(len(combos))]
        # Keep the baseline's action conversion in poke-env's authoritative
        # doubles bridge instead of constructing orders by hand.
        from poke_env.environment.doubles_env import DoublesEnv

        return DoublesEnv.action_to_order(np.asarray(combo, dtype=np.int64), battle, strict=False)
