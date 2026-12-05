"""Small synchronous two-perspective collector with explicit censored episodes.

Policies receive GeneralActorView only. Terminal results go to each player's
last decision, including a player waiting at the final boundary. No alternating
sign flips, reset-state bootstrap, timeout draws or partial-game admission.
"""
from dataclasses import dataclass
import math
import random

from .restricted_capability import require


@dataclass(frozen=True)
class PolicyDecision:
    candidate: int
    log_probability: float
    value: float
    version: str


class UniformPolicy:
    """Own-menu diagnostic selector; no strength or neural throughput claim."""
    def __init__(self, seed):
        self.rng = random.Random(seed)

    def select(self, actor):
        count = len(actor.preview_orders if actor.phase == 'preview' else actor.pairs)
        require(count > 0, 'Policy called for a side without an action')
        return PolicyDecision(self.rng.randrange(count), -math.log(count), 0.0, 'uniform-diagnostic-v1')


def collect_game(pool, index, team_ids, seed, policies, *, information_mode='cts',
                 permutations=None, maximum_boundaries=512, training=False, snapshot_stride=0):
    require(type(maximum_boundaries) is int and maximum_boundaries >= 1, 'Positive collector boundary cap required')
    require(type(policies) in (tuple,list) and len(policies) == 2, 'Two independent side policies required')
    require(type(snapshot_stride) is int and snapshot_stride >= 0, 'Invalid snapshot stride')
    reset = pool.reset_training if training else pool.reset_validation
    views = reset(index, team_ids, seed, information_mode=information_mode, permutations=permutations)
    trajectories, pending = [[],[]], [None,None]
    boundaries = decisions = snapshots = 0

    def finish(side, view, reward=0, terminated=False, truncated=False):
        if pending[side] is not None:
            pending[side].update(reward=reward, terminated=terminated, truncated=truncated,
                next_actor=view.actor.as_json(), bootstrap_allowed=not terminated and view.actor.phase != 'wait')
            trajectories[side].append(pending[side])
            pending[side] = None
        else:
            require(reward == 0, 'Terminal reward has no player decision to receive it')

    for boundary in range(maximum_boundaries):
        if snapshot_stride and boundary % snapshot_stride == 0:
            snapshot = pool.snapshot_trusted(index)
            try:
                views = pool.restore_trusted(index,snapshot)
            finally:
                pool.release_snapshot(snapshot)
            snapshots += 1
        choices = []
        for side, view in enumerate(views):
            if view.action_count:
                finish(side,view)
                result = policies[side].select(view.actor)
                require(type(result) is PolicyDecision and type(result.candidate) is int
                        and math.isfinite(result.log_probability) and result.log_probability <= 0
                        and math.isfinite(result.value) and bool(result.version), 'Invalid behavior-policy sample')
                choice = view.select(result.candidate)
                pending[side] = {'episode':view.episode, 'side':side, 'boundary':boundary,
                    'actor':view.actor.as_json(), 'candidate':result.candidate,
                    'old_log_probability':result.log_probability, 'old_value':result.value,
                    'policy_version':result.version, 'phase':view.actor.phase}
                choices.append(choice)
                decisions += 1
            else:
                choices.append(None)
        result = pool.step(index,choices)
        boundaries += 1
        views = result.views
        if result.terminated:
            for side in range(2):
                finish(side,views[side],result.rewards[side],True,False)
            return {'complete':True, 'terminated':True, 'truncated':False,
                'boundaries':boundaries, 'actor_decisions':decisions, 'trajectories':trajectories,
                'rewards':list(result.rewards), 'terminal_reason':result.terminal_reason,
                'owned_snapshots':snapshots}
        require(result.rewards == (0,0) and not result.truncated, 'Unexpected nonterminal outcome')
    cutoff = pool.administrative_cutoff(index,'collector-boundary-cap')
    for side in range(2):
        finish(side,cutoff.views[side],0,False,True)
    return {'complete':False, 'terminated':False, 'truncated':True,
        'boundaries':boundaries, 'actor_decisions':decisions, 'trajectories':trajectories,
        'rewards':[0,0], 'terminal_reason':None, 'cutoff_reason':cutoff.cutoff_reason,
        'owned_snapshots':snapshots}
