"""Synchronous native slots with batched actor-only inference and replayable pauses.

The pool is used sequentially. A tick has no outstanding choices on return.
Cross-process recovery replays committed native choices; opaque snapshots are
never serialized or exposed to the network. A pause is neither censoring nor a
terminal transition. Complete-game PPO remains the only learner input.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import math
import time

import numpy as np
import torch

from .restricted_capability import require
from .restricted_collector import PolicyDecision
from .smoke_model import encode, collate, parameter_hash

SESSION_SCHEMA = 'committed-native-session-v1'
BATCH_SCHEMA = 'synchronous-batched-collector-v1'


def actor_hash(actor):
    h = hashlib.sha256()
    h.update(repr((actor.schema, actor.phase, actor.revision)).encode())
    for key, array in [('pairs', actor.pairs), ('preview_orders', actor.preview_orders), *sorted(actor.observation.items())]:
        h.update(repr((key, array.dtype.str, array.shape)).encode())
        h.update(array.tobytes())
    return h.hexdigest()


class NativeSession:
    def __init__(self, pool, index, spec, team_ids, version, maximum_boundaries=512, *, training=True):
        require(type(maximum_boundaries) is int and maximum_boundaries > 0, 'Positive boundary cap required')
        self.pool, self.index, self.spec = pool, index, spec
        self.version, self.maximum_boundaries, self.training = version, maximum_boundaries, training
        self.team_ids = list(team_ids)
        reset = pool.reset_training if training else pool.reset_validation
        self.views = reset(index, self.team_ids, spec['seed'], information_mode=spec['mode'], permutations=spec['permutations'])
        self.history, self.trajectories, self.pending = [], [[], []], [None, None]
        self.decisions = 0
        self.game = None

    def _finish(self, side, view, reward=0, terminated=False, truncated=False):
        if self.pending[side] is not None:
            self.pending[side].update(reward=reward, terminated=terminated, truncated=truncated,
                next_actor=view.actor.as_json(), bootstrap_allowed=not terminated and view.actor.phase != 'wait')
            self.trajectories[side].append(self.pending[side])
            self.pending[side] = None
        else:
            require(reward == 0, 'Terminal reward without player decision')

    def advance(self, decisions):
        require(self.game is None and type(decisions) is list and len(decisions) == 2, 'Live session and two sides required')
        choices = []
        for view, decision in zip(self.views, decisions, strict=True):
            if not view.action_count:
                require(decision is None, 'Waiting side cannot submit a decision')
                choices.append(None)
            else:
                require(type(decision) is PolicyDecision and type(decision.candidate) is int
                        and math.isfinite(decision.log_probability) and decision.log_probability <= 0
                        and math.isfinite(decision.value) and -1 <= decision.value <= 1
                        and decision.version == self.version, 'Invalid or stale behavior decision')
                choices.append(view.select(decision.candidate))
        before = [actor_hash(v.actor) for v in self.views]
        result = self.pool.step(self.index, choices)
        # Commit collector metadata only after the transactional environment step succeeds.
        for side, (view, decision) in enumerate(zip(self.views, decisions, strict=True)):
            if decision is not None:
                self._finish(side, view)
                self.pending[side] = {'episode': f'game-{self.spec["id"]}', 'side': side,
                    'boundary': len(self.history), 'actor': view.actor.as_json(), 'candidate': decision.candidate,
                    'old_log_probability': decision.log_probability, 'old_value': decision.value,
                    'policy_version': decision.version, 'phase': view.actor.phase}
                self.decisions += 1
        self.views = result.views
        require(result.terminated or (result.rewards == (0, 0) and not result.truncated), 'Unexpected native outcome')
        cutoff = not result.terminated and len(self.history) + 1 == self.maximum_boundaries
        if cutoff:
            result = self.pool.administrative_cutoff(self.index, 'collector-boundary-cap')
            self.views = result.views
        record = {'decisions': [asdict(d) if d is not None else None for d in decisions],
            'before': before, 'after': [actor_hash(v.actor) for v in self.views],
            'rewards': list(result.rewards), 'terminated': result.terminated, 'truncated': result.truncated}
        self.history.append(record)
        if result.terminated or result.truncated:
            for side in range(2):
                self._finish(side, self.views[side], result.rewards[side], result.terminated, result.truncated)
            self.game = {'complete': result.terminated, 'terminated': result.terminated, 'truncated': result.truncated,
                'boundaries': len(self.history), 'actor_decisions': self.decisions, 'trajectories': self.trajectories,
                'rewards': list(result.rewards), 'terminal_reason': result.terminal_reason, 'owned_snapshots': 0}
            if result.truncated:
                self.game['cutoff_reason'] = result.cutoff_reason
        return record

    def state(self):
        return {'schema': SESSION_SCHEMA, 'spec': self.spec, 'team_ids': self.team_ids, 'version': self.version,
            'maximum_boundaries': self.maximum_boundaries, 'training': self.training, 'history': self.history}

    @classmethod
    def recover(cls, pool, index, state):
        require(state['schema'] == SESSION_SCHEMA, 'Unknown native session schema')
        session = cls(pool, index, state['spec'], state['team_ids'], state['version'],
                      state['maximum_boundaries'], training=state['training'])
        for expected in state['history']:
            require(session.game is None, 'Journal continues after terminal/cutoff')
            decisions = [None if d is None else PolicyDecision(**d) for d in expected['decisions']]
            actual = session.advance(decisions)
            require(actual == expected, 'Native session prefix replay mismatch')
        return session


class BatchedPolicy:
    def __init__(self, model, rows, maximum_batch=16):
        require(type(maximum_batch) is int and maximum_batch >= 1, 'Positive inference batch size required')
        self.model, self.version = model, parameter_hash(model)
        self.device = next(model.parameters()).device
        self.maximum_batch = maximum_batch
        self.generators = {(r['id'], side): torch.Generator(device=self.device).manual_seed(seed)
            for r in rows for side, seed in enumerate(r['policy_seeds'])}
        require(len(self.generators) == 2 * len(rows), 'Duplicate game identities')
        self.metrics = {'actors': 0, 'forward_calls': 0, 'encoding_seconds': 0., 'inference_seconds': 0.,
                        'largest_batch': 0, 'maximum_context_chunks': 0}

    def select_many(self, requests):
        """Only (opaque orchestration key, GeneralActorView) pairs reach encoding."""
        require(len({key for key, _ in requests}) == len(requests), 'Duplicate actor sampling key')
        begin = time.perf_counter()
        rows = [(key, encode(actor, self.model.config)) for key, actor in requests]
        # Separate preview and exponentially sized context buckets to limit padding.
        rows.sort(key=lambda x: (x[1].phase == 0, len(x[1].context).bit_length(), x[0]))
        self.metrics['encoding_seconds'] += time.perf_counter() - begin
        result = {}
        begin = time.perf_counter()
        for offset in range(0, len(rows), self.maximum_batch):
            part = rows[offset:offset + self.maximum_batch]
            batch = collate([r for _, r in part], self.device)
            with torch.no_grad():
                lp, value, _ = self.model(batch)
                for i, (key, row) in enumerate(part):
                    require(key in self.generators, 'Unknown player RNG stream')
                    probabilities = lp[i, :len(row.candidates)].exp()
                    candidate = int(torch.multinomial(probabilities, 1, generator=self.generators[key]).item())
                    result[key] = PolicyDecision(candidate, float(lp[i, candidate]), float(value[i]), self.version)
            self.metrics['forward_calls'] += 1
            self.metrics['largest_batch'] = max(self.metrics['largest_batch'], len(part))
            self.metrics['maximum_context_chunks'] = max(self.metrics['maximum_context_chunks'],
                max(len(r.context) for _, r in part))
        self.metrics['actors'] += len(rows)
        self.metrics['inference_seconds'] += time.perf_counter() - begin
        return result

    def state(self):
        return {'version': self.version, 'maximum_batch': self.maximum_batch,
            'generators': [{'game': game, 'side': side, 'state': g.get_state().tolist()}
                for (game, side), g in sorted(self.generators.items())], 'metrics': self.metrics}

    def restore(self, state):
        require(state['version'] == self.version and state['maximum_batch'] == self.maximum_batch,
                'Behavior or inference batch contract changed')
        rows = state['generators']
        keys = [(r['game'], r['side']) for r in rows]
        require(len(set(keys)) == len(keys) and set(keys) == set(self.generators), 'Player RNG coverage changed')
        for row, key in zip(rows, keys, strict=True):
            self.generators[key].set_state(torch.tensor(row['state'], dtype=torch.uint8))
        self.metrics = dict(state['metrics'])


class BatchedCollector:
    def __init__(self, pool, team_ids, model, rows, *, maximum_batch=16, maximum_boundaries=512, training=True):
        require(rows and len({r['id'] for r in rows}) == len(rows), 'Unique scheduled games required')
        self.pool, self.team_ids, self.rows = pool, list(team_ids), rows
        self.maximum_boundaries, self.training = maximum_boundaries, training
        self.policy = BatchedPolicy(model, rows, maximum_batch)
        self.cursor, self.ticks, self.sessions, self.completed = 0, 0, {}, {}
        self._fill()

    def _fill(self):
        for index in range(self.pool.width):
            if index not in self.sessions and self.cursor < len(self.rows):
                spec = self.rows[self.cursor]
                self.sessions[index] = NativeSession(self.pool, index, spec,
                    [self.team_ids[t] for t in spec['teams']], self.policy.version, self.maximum_boundaries, training=self.training)
                self.cursor += 1

    @property
    def done(self):
        return not self.sessions and self.cursor == len(self.rows)

    def tick(self):
        require(not self.done, 'Collector already complete')
        requests = [((s.spec['id'], side), view.actor) for _, s in sorted(self.sessions.items())
                    for side, view in enumerate(s.views) if view.action_count]
        decisions = self.policy.select_many(requests)
        for index, session in list(sorted(self.sessions.items())):
            session.advance([decisions.get((session.spec['id'], side)) for side in range(2)])
            if session.game is not None:
                self.completed[session.spec['id']] = session.game
                del self.sessions[index]
        self.ticks += 1
        self._fill()

    def finish(self):
        while not self.done:
            self.tick()
        require(parameter_hash(self.policy.model) == self.policy.version, 'Behavior policy changed during collection')
        return [self.completed[r['id']] for r in self.rows]

    def state(self):
        require(parameter_hash(self.policy.model) == self.policy.version, 'Behavior policy changed before pause')
        return {'schema': BATCH_SCHEMA, 'team_ids': self.team_ids, 'rows': self.rows,
            'width': self.pool.width, 'maximum_boundaries': self.maximum_boundaries, 'training': self.training,
            'cursor': self.cursor, 'ticks': self.ticks, 'policy': self.policy.state(),
            'sessions': [{'index': index, 'state': session.state()} for index, session in sorted(self.sessions.items())],
            'completed': [{'id': key, 'game': value} for key, value in sorted(self.completed.items())]}

    @classmethod
    def recover(cls, pool, model, state):
        require(state['schema'] == BATCH_SCHEMA and state['width'] == pool.width, 'Collector schema or width changed')
        require(0 <= state['cursor'] <= len(state['rows']), 'Invalid schedule cursor')
        collector = cls.__new__(cls)
        collector.pool, collector.team_ids, collector.rows = pool, state['team_ids'], state['rows']
        require(len({r['id'] for r in collector.rows}) == len(collector.rows), 'Duplicate schedule identities')
        collector.maximum_boundaries, collector.training = state['maximum_boundaries'], state['training']
        collector.cursor, collector.ticks = state['cursor'], state['ticks']
        collector.policy = BatchedPolicy(model, collector.rows, state['policy']['maximum_batch'])
        collector.policy.restore(state['policy'])
        collector.completed = {r['id']: r['game'] for r in state['completed']}
        require(len(collector.completed) == len(state['completed']), 'Duplicate completed game')
        collector.sessions = {}
        for row in state['sessions']:
            index, s = row['index'], row['state']
            require(type(index) is int and 0 <= index < pool.width and index not in collector.sessions,
                    'Invalid or duplicate live slot')
            require(s['version'] == collector.policy.version and s['training'] == collector.training
                    and s['maximum_boundaries'] == collector.maximum_boundaries, 'Session contract changed')
            require(s['team_ids'] == [collector.team_ids[t] for t in s['spec']['teams']], 'Session team binding changed')
            collector.sessions[index] = NativeSession.recover(pool, index, s)
            require(collector.sessions[index].game is None, 'Completed session in live set')
        active_ids = [s.spec['id'] for s in collector.sessions.values()]
        expected = {r['id']: r for r in collector.rows[:collector.cursor]}
        require(len(active_ids) == len(set(active_ids)) and not set(active_ids) & set(collector.completed)
                and set(active_ids) | set(collector.completed) == set(expected), 'Lost, duplicated or foreign scheduled game')
        require(all(s.spec == expected[s.spec['id']] for s in collector.sessions.values()), 'Live schedule row changed')
        require(len(collector.sessions) == min(pool.width, len(collector.rows) - len(collector.completed)),
                'Incomplete active slot coverage')
        return collector
