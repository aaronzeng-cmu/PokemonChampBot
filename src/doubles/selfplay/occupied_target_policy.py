"""Score the original joint heuristic on targets visible at the choice boundary."""

from dataclasses import replace

from .actions import SemanticAction
from .diverse_opponents import JointHeuristic


class OccupiedTargetHeuristic(JointHeuristic):
    """Prefer legal pairs whose explicit targets still occupy their active slots."""

    def __init__(self, dex):
        super().__init__(dex)
        self.types.setdefault('???', {})
        self.version = self.version.replace('heuristic-v1:', 'heuristic-occupied-targets-v1:')

    def decision(self, actor):
        if actor.phase != 'move':
            return super().decision(actor)
        present = {int(row[6])+1 for row in actor.observation['foe'] if row[6] >= 0 and row[5] != 1}
        present.update(-int(row[9])-1 for row in actor.observation['own'] if row[9] >= 0 and row[6] > 0)
        keep = [i for i, pair in enumerate(actor.pairs) if self._occupied_pair(pair, present)]
        if not keep or len(keep) == len(actor.pairs):
            return super().decision(actor)
        choice = super().decision(replace(actor, pairs=actor.pairs[keep]))
        return replace(choice, candidate=keep[choice.candidate])

    @staticmethod
    def _occupied_pair(pair, present):
        for slot, code in enumerate(pair):
            action = SemanticAction.decode(int(code), slot)
            if action.kind == 'move' and action.target and action.target not in present:
                return False
        return True
