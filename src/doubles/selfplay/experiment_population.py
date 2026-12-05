"""Versioned actor-only population collection; one learner stream per game.

The accepted symmetric collector remains unchanged. Frozen opponent decisions
are retained for audit, but never enter the PPO objective or advantage statistics.
"""
from __future__ import annotations

from dataclasses import asdict
import math
import time

import torch

from .actor_coordinates import canonical
from .batched_rollout import NativeSession, actor_hash
from .coordinate_policy import CoordinateBank
from .restricted_capability import require
from .restricted_collector import PolicyDecision
from .smoke_model import parameter_hash, from_json, encode
from .smoke_ppo import Sample, gae
from .three_team_pilot_audit import validate_stream


class RoleSession(NativeSession):
    """Same transactional episode clock, with independently bound side versions."""
    def advance(self, decisions):
        require(self.game is None and type(decisions) is list and len(decisions) == 2,
                'Live session and two decisions required')
        choices = []
        for side, (view, decision) in enumerate(zip(self.views, decisions, strict=True)):
            if not view.action_count:
                require(decision is None, 'Waiting side submitted a decision')
                choices.append(None)
            else:
                require(type(decision) is PolicyDecision and type(decision.candidate) is int
                    and math.isfinite(decision.log_probability) and decision.log_probability <= 0
                    and math.isfinite(decision.value) and -1 <= decision.value <= 1
                    and decision.version == self.version[side], 'Wrong side behavior version')
                choices.append(view.select(decision.candidate))
        before = [actor_hash(v.actor) for v in self.views]
        result = self.pool.step(self.index, choices)
        for side, (view, decision) in enumerate(zip(self.views, decisions, strict=True)):
            if decision is not None:
                self._finish(side, view)
                self.pending[side] = {'episode': f'game-{self.spec["id"]}', 'side': side,
                    'boundary': len(self.history), 'actor': view.actor.as_json(),
                    'candidate': decision.candidate, 'old_log_probability': decision.log_probability,
                    'old_value': decision.value, 'policy_version': decision.version, 'phase': view.actor.phase}
                self.decisions += 1
        self.views = result.views
        require(result.terminated or (result.rewards == (0, 0) and not result.truncated), 'Invalid outcome')
        if not result.terminated and len(self.history) + 1 == self.maximum_boundaries:
            result = self.pool.administrative_cutoff(self.index, 'population-boundary-cap')
            self.views = result.views
        record = {'decisions': [asdict(d) if d is not None else None for d in decisions],
            'before': before, 'after': [actor_hash(v.actor) for v in self.views],
            'rewards': list(result.rewards), 'terminated': result.terminated, 'truncated': result.truncated}
        self.history.append(record)
        if result.terminated or result.truncated:
            for side in range(2):
                self._finish(side, self.views[side], result.rewards[side], result.terminated, result.truncated)
            self.game = {'complete': result.terminated, 'terminated': result.terminated,
                'truncated': result.truncated, 'boundaries': len(self.history),
                'actor_decisions': self.decisions, 'trajectories': self.trajectories,
                'rewards': list(result.rewards), 'terminal_reason': result.terminal_reason, 'owned_snapshots': 0}
        return record


class Population:
    def __init__(self, models, rows, maximum_batch):
        require('learner' in models and set(models) <= {'learner', 'current', 'initial', 'previous'},
                'Explicit small policy population required')
        self.models, self.rows = models, rows
        self.banks = {name: CoordinateBank(model, rows, maximum_batch) for name, model in models.items()}
        device = next(models['learner'].parameters()).device
        self.uniform = {(r['id'], s): torch.Generator(device=device).manual_seed(seed)
            for r in rows for s, seed in enumerate(r['policy_seeds'])}
        self.device = device
        self.specs = {r['id']: r for r in rows}
        require(len(self.specs) == len(rows), 'Duplicate population game')

    def role(self, key):
        row = self.specs[key[0]]
        return 'learner' if key[1] == row['learner_side'] else row['opponent']

    def version(self, name):
        return 'uniform-torch-v1' if name == 'uniform' else self.banks[name].version

    def versions(self, row):
        require(type(row['learner_side']) is int and row['learner_side'] in (0, 1), 'Explicit learner side required')
        return [self.version('learner' if s == row['learner_side'] else row['opponent']) for s in range(2)]

    def guard(self):
        require(all(parameter_hash(m) == self.banks[k].version for k, m in self.models.items()),
                'Policy changed inside a frozen rollout')

    def select_many(self, requests):
        require(len({k for k, _ in requests}) == len(requests), 'Duplicate population actor')
        result = {}
        for name, bank in self.banks.items():
            part = [(k, a) for k, a in requests if self.role(k) == name]
            if part:
                result.update(bank.select_many(part))
        for key, actor in requests:
            role = self.role(key)
            require(role in self.banks or role == 'uniform', 'Missing frozen population member')
            if role == 'uniform':
                count = len(actor.preview_orders if actor.phase == 'preview' else actor.pairs)
                law = torch.ones(count, device=self.device)
                candidate = int(torch.multinomial(law, 1, generator=self.uniform[key]).item())
                result[key] = PolicyDecision(candidate, -math.log(count), 0., self.version(role))
        return result

    def state(self):
        self.guard()
        return {'banks': {k: b.state() for k, b in self.banks.items()},
            'uniform': [{'game': k[0], 'side': k[1], 'state': g.get_state().tolist()}
                        for k, g in sorted(self.uniform.items())]}

    def restore(self, state):
        require(set(state['banks']) == set(self.banks), 'Population membership changed')
        for name, bank in self.banks.items():
            bank.restore(state['banks'][name])
        rows = state['uniform']; keys = [(r['game'], r['side']) for r in rows]
        require(len(keys) == len(set(keys)) and set(keys) == set(self.uniform), 'Uniform RNG coverage changed')
        for row, key in zip(rows, keys, strict=True):
            self.uniform[key].set_state(torch.tensor(row['state'], dtype=torch.uint8))


class PopulationCollector:
    def __init__(self, pool, team_ids, models, rows, *, maximum_batch=12, maximum_boundaries=512, training=False):
        require(rows and len({r['id'] for r in rows}) == len(rows), 'Unique nonempty schedule required')
        self.pool, self.team_ids, self.rows = pool, list(team_ids), rows
        self.maximum_batch, self.maximum_boundaries, self.training = maximum_batch, maximum_boundaries, training
        self.policy = Population(models, rows, maximum_batch)
        self.cursor, self.ticks, self.sessions, self.completed = 0, 0, {}, {}
        self._fill()

    def _fill(self):
        for index in range(self.pool.width):
            if index not in self.sessions and self.cursor < len(self.rows):
                row = self.rows[self.cursor]
                self.sessions[index] = RoleSession(self.pool, index, row,
                    [self.team_ids[t] for t in row['teams']], self.policy.versions(row),
                    self.maximum_boundaries, training=self.training)
                self.cursor += 1

    @property
    def done(self):
        return not self.sessions and self.cursor == len(self.rows)

    def tick(self):
        require(not self.done, 'Completed population collector')
        requests = [((s.spec['id'], side), v.actor) for _, s in sorted(self.sessions.items())
                    for side, v in enumerate(s.views) if v.action_count]
        decisions = self.policy.select_many(requests)
        for index, session in list(sorted(self.sessions.items())):
            session.advance([decisions.get((session.spec['id'], s)) for s in range(2)])
            if session.game is not None:
                self.completed[session.spec['id']] = session.game
                del self.sessions[index]
        self.ticks += 1
        self._fill()

    def finish(self, deadline=float('inf'), *, failure_path=None):
        try:
            while not self.done:
                require(time.perf_counter() < deadline, 'Population collection wall cap; no replacement')
                self.tick()
            self.policy.guard()
            result = [self.completed[r['id']] for r in self.rows]
            require(all(g['complete'] and g['terminated'] and not g['truncated'] for g in result),
                    'Incomplete population game; preserve and fail')
            return result
        except BaseException as exc:
            if failure_path is not None:
                from pathlib import Path
                from .provenance import write_json
                from .rollout_storage import dumps
                folder = Path(failure_path); folder.mkdir()
                write_json(folder/'failure.json', {'error': repr(exc), 'cursor': self.cursor,
                    'ticks': self.ticks, 'completed_ids': sorted(self.completed), 'retry_allowed': False})
                # Preserve every committed prefix and completed/censored game,
                # even if a changed policy itself caused the guard failure.
                evidence = {'rows': self.rows, 'completed': self.completed,
                    'sessions': [{'index': i, 'state': s.state()} for i,s in sorted(self.sessions.items())]}
                (folder/'committed-evidence.json.gz').write_bytes(dumps(evidence))
            raise

    def state(self):
        return {'schema': 'population-collector-v1', 'team_ids': self.team_ids, 'rows': self.rows,
            'maximum_batch': self.maximum_batch, 'maximum_boundaries': self.maximum_boundaries,
            'training': self.training, 'width': self.pool.width, 'cursor': self.cursor, 'ticks': self.ticks,
            'policy': self.policy.state(), 'sessions': [{'index': i, 'state': s.state()}
                for i, s in sorted(self.sessions.items())],
            'completed': [{'id': k, 'game': v} for k, v in sorted(self.completed.items())]}

    @classmethod
    def recover(cls, pool, models, state):
        require(state['schema'] == 'population-collector-v1' and pool.width == state['width'], 'Collector schema/width drift')
        obj = cls.__new__(cls)
        for key in ('team_ids', 'rows', 'maximum_batch', 'maximum_boundaries', 'training', 'cursor', 'ticks'):
            setattr(obj, key, state[key])
        obj.pool = pool
        require(type(obj.cursor) is int and 0 <= obj.cursor <= len(obj.rows)
                and len({r['id'] for r in obj.rows}) == len(obj.rows), 'Invalid population cursor/schedule')
        obj.policy = Population(models, obj.rows, obj.maximum_batch); obj.policy.restore(state['policy'])
        obj.completed = {r['id']: r['game'] for r in state['completed']}
        require(len(obj.completed) == len(state['completed']), 'Duplicate completed population game')
        obj.sessions = {}
        for row in state['sessions']:
            i, s = row['index'], row['state']
            require(type(i) is int and 0 <= i < pool.width and i not in obj.sessions
                and s['version'] == obj.policy.versions(s['spec']) and s['training'] == obj.training
                and s['maximum_boundaries'] == obj.maximum_boundaries
                and s['team_ids'] == [obj.team_ids[t] for t in s['spec']['teams']], 'Live role/session drift')
            obj.sessions[i] = RoleSession.recover(pool, i, s)
            require(obj.sessions[i].game is None, 'Completed session in live set')
        active = [s.spec['id'] for s in obj.sessions.values()]
        expected = {r['id']: r for r in obj.rows[:obj.cursor]}
        require(len(active) == len(set(active)) and not set(active) & set(obj.completed)
            and set(active) | set(obj.completed) == set(expected)
            and all(s.spec == expected[s.spec['id']] for s in obj.sessions.values())
            and len(obj.sessions) == min(pool.width, len(obj.rows) - len(obj.completed)), 'Lost/foreign population game')
        require(all(g['complete'] and not g['truncated'] for g in obj.completed.values()), 'Censored saved game')
        return obj


def learner_samples(games, rows, population, config):
    """Validate both raw streams, then compute GAE for the learner alone."""
    require(len(games) == len(rows) > 0, 'Exact rollout schedule required')
    samples = []
    for game, row in zip(games, rows, strict=True):
        require(game['complete'] is True and game['terminated'] is True and game['truncated'] is False,
                'Censored games cannot train')
        versions = population.versions(row)
        for side in range(2):
            validate_stream(game, side, versions[side])
        side = row['learner_side']; stream = game['trajectories'][side]
        advantages, targets = gae([t['reward'] for t in stream], [t['old_value'] for t in stream],
            [t['terminated'] for t in stream], config['gamma'], config['gae_lambda'])
        for t, advantage, target in zip(stream, advantages, targets, strict=True):
            chart = canonical(from_json(t['actor']))
            samples.append(Sample(encode(chart.actor, config['model']), chart.to_canonical[t['candidate']],
                t['old_log_probability'], t['old_value'], float(advantage), float(target), t['phase'], side, versions[side]))
    require({s.version for s in samples} == {population.version('learner')}, 'Mixed learner behavior')
    return samples
