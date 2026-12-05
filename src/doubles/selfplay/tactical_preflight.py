"""Training-actor objective fixtures and correction-aware uniform legality.

These objective controls are counterfactual actor-space fixtures. They execute
no simulator battles, optimizer steps, primary training or holdout evaluation.
"""
from dataclasses import replace
import copy
import json

from .actions import SemanticAction
from .campaign_preparation import binding
from .provenance import canonical_bytes, digest
from .restricted_capability import require
from .restricted_collector import UniformPolicy
from .smoke_model import from_json, parameter_hash
from .smoke_ppo import rng_state, state_hash
from .training_adapter import LearnerView, immutable_actor, StepResult
from .tactical_corrections import CorrectionSession, CorrectedStep


def uniform_game(pool, row, ids, deadline):
    import time
    versions = ['uniform-diagnostic-v1']*2
    session = CorrectionSession(pool, 0, row, [ids[t] for t in row['teams']], versions, 512, training=False)
    policies = [UniformPolicy(s) for s in row['policy_seeds']]
    while session.game is None:
        require(time.perf_counter() < deadline, 'Uniform legality wall cap')
        selected = {key: policies[key[1]].select(actor) for key, actor in session.requests()}
        session.advance(session.staged_decisions(selected))
    require(session.game['complete'] and not session.game['truncated'], 'Incomplete uniform legality game')
    return session.game


def alternative(actor):
    """Every sampled actionable slot has another request-visible alternative."""
    if actor.phase != 'move' or len(actor.pairs) < 16:
        return False
    for slot in (0, 1):
        kinds = {(a.kind, a.move_slot if a.kind == 'move' else 0)
                 for code in actor.pairs[:, slot] for a in [SemanticAction.decode(int(code), slot)]
                 if a.kind != 'pass'}
        if kinds and len(kinds) < 2:
            return False
    return True


def corrected(actor, candidate):
    raw = actor.as_json()
    ctx = json.loads(actor.observation['context'].tobytes())
    pair = actor.pairs[candidate]
    slot = next(s for s, code in enumerate(pair) if int(code) != 0)
    action = SemanticAction.decode(int(pair[slot]), slot)
    if action.kind == 'switch':
        ctx['own_menu'][slot]['trapped'] = True
        keep = [p for p in raw['pairs'] if SemanticAction.decode(p[slot], slot).kind != 'switch']
    else:
        ctx['own_menu'][slot]['moves'][action.move_slot-1]['disabled'] = True
        keep = [p for p in raw['pairs'] if not (
            (a := SemanticAction.decode(p[slot], slot)).kind == 'move' and a.move_slot == action.move_slot)]
    require(keep and len(keep) < len(raw['pairs']), 'Objective fixture must correct the chosen support')
    raw['pairs'] = keep
    raw['revision'] += 1
    raw['observation']['context'] = list(canonical_bytes(ctx))
    return immutable_actor(from_json(raw))


class ObjectivePool:
    def __init__(self, actor, side):
        self.initial = tuple(LearnerView(immutable_actor(actor), 'objective', s, 'fixture') for s in (0, 1))
        self.side, self.n = side, 0

    def reset_validation(self, *_args, **_kwargs):
        self.views = self.initial
        self.n = 0
        return self.views

    def step(self, _index, choices):
        if not self.n:
            views = list(self.views)
            views[self.side] = replace(views[self.side], actor=corrected(views[self.side].actor, choices[self.side].candidate))
            self.views = tuple(views)
            self.n += 1
            return CorrectedStep(self.views, (0, 0), False, False, None, correction_side=self.side)
        views = []
        rewards = [1 if s == self.side else -1 for s in (0, 1)]
        for s, view in enumerate(self.views):
            raw = view.actor.as_json()
            raw.update(phase='terminal', pairs=[], preview_orders=[])
            raw['revision'] += 1
            raw['observation']['field'][2] = rewards[s]
            views.append(replace(view, actor=immutable_actor(from_json(raw))))
        self.views = tuple(views)
        return StepResult(self.views, tuple(rewards), True, False, 'actor-objective-fixture')


def corrected_learner_controls(m, labels, models):
    from .tactical_learning import TacticalPopulation, pack_and_audit
    from . import archival_contract as archive
    dex = archive.strict_json(archive.checked(m['dex']))
    before_versions = {k: parameter_hash(v) for k, v in models.items()}
    before_rng = state_hash(rng_state())
    fixtures = {}
    for label in labels:
        require(label['source']['purpose'] == 'train', 'Objective actor crosses training split')
        actor = from_json(label['actor'])
        mode = ('cts', 'ots')[int(actor.observation['field'][1])]
        if mode not in fixtures and alternative(actor):
            fixtures[mode] = (actor, label)
        if len(fixtures) == 2:
            break
    require(set(fixtures) == {'cts', 'ots'}, 'Both real training-actor information modes required')
    result = []
    for mode in ('cts', 'ots'):
        actor, label = fixtures[mode]
        for side in (0, 1):
            row = {'id': side, 'mode': mode, 'seed': [1, 2, 3, 4], 'teams': [0, 1],
                'permutations': [list(range(6))]*2, 'learner_side': side,
                'policy_seeds': [2026103008, 2026103009], 'opponent': 'predecessor'}
            pop = TacticalPopulation(models, [row], 12, dex)
            session = CorrectionSession(ObjectivePool(actor, side), 0, row, ['fixture-own', 'fixture-other'],
                                        pop.versions(row), 16, training=False)
            session.advance(session.staged_decisions(pop.select_many(session.requests())))
            held_before = digest(pop.banks['predecessor'].state()['generators'])
            learner_before = digest(pop.banks['learner'].state()['generators'])
            require([key[1] for key, _ in session.requests()] == [side], 'Held player requested a new draw')
            session.advance(session.staged_decisions(pop.select_many(session.requests())))
            require(held_before == digest(pop.banks['predecessor'].state()['generators'])
                and learner_before != digest(pop.banks['learner'].state()['generators']),
                'Correction resampled held player or failed to draw for learner')
            game = session.game
            samples, _ = pack_and_audit(models, pop, [game], [row], m['learner'])
            stream = game['trajectories'][side]
            require(len(samples) == len(stream) == 2 and len(game['trajectories'][1-side]) == 1
                and stream[0]['request_correction'] is True and stream[0]['reward'] == 0,
                'Information decision dropped or held player double credited')
            v0, v1 = [t['old_value'] for t in stream]
            gamma, lam = m['learner']['gamma'], m['learner']['gae_lambda']
            expected = [gamma*v1-v0+gamma*lam*(1-v1), 1-v1]
            require(all(abs(s.advantage-e) < 1e-12 and abs(s.target-(e+s.old_value)) < 1e-12
                        for s, e in zip(samples, expected, strict=True)),
                    'Corrected-learner expanded GAE/discount/terminal target mismatch')
            result.append({'mode': mode, 'learner_side': side, 'source': label['source'],
                'source_state_sha256': label['state_sha256'], 'game_sha256': digest(game),
                'advantages': expected, 'value_targets': [s.target for s in samples],
                'held_rng': held_before, 'learner_decisions': 2, 'opponent_decisions': 1,
                'new_battle_executions': 0, 'optimizer_steps': 0, 'primary_credit': 0})
    require(before_versions == {k: parameter_hash(v) for k, v in models.items()}
        and before_rng == state_hash(rng_state()), 'Objective fixture changed model/global RNG')
    return result

