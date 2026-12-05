"""Matched evaluation schedules with predeclared changes of player assignment."""

import random

from .diverse_design import contexts
from .provenance import digest
from .restricted_capability import require


def mirrored_contexts(seed, phase, team_ids, rotations):
    """Swap the policies across the same physical teams, rosters and simulator seed."""
    n = len(team_ids)
    require(2 <= n == len(set(team_ids)) and type(rotations) is int and 2 <= rotations <= n-1
            and rotations % 2 == 0, 'Distinct families and even, nonrepeating rotations required')
    rng = random.Random(int(digest(['mirrored-team-offsets-v1', seed, phase]), 16))
    offsets = rng.sample(range(1, n), rotations)
    schedule = []
    for i, row in enumerate(contexts(seed, phase, team_ids, n*rotations)):
        cycle, team = divmod(i, n)
        pair = [team, (team+offsets[cycle]) % n]
        mirror = row['context_id']
        for side in range(2):
            schedule.append(dict(row, id=len(schedule), context_id=digest([mirror, side]), mirror_id=mirror,
                                 teams=pair.copy(), mode=('cts', 'ots')[cycle % 2], learner_side=side))
    return schedule
