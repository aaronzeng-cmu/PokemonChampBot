"""Matched PPO continuations and a strictly separate supervised warm start."""
from __future__ import annotations
import copy
from pathlib import Path
import time
import numpy as np
import torch
from . import archival_contract as archive, experiment_checkpoint as checkpoint
from .campaign_preparation import binding, seal
from .coordinate_policy import CoordinateModel
from .diverse_coordinates import canonical
from .diverse_opponents import FastCoordinateBank, JointHeuristic
from .diverse_learning import model_from_parent
from .experiment_population import Population, PopulationCollector, RoleSession
from .experiment_storage import GameWriter, read_batch, checked_index
from .learning_experiment import audit_update, target, population_rng
from .provenance import write_json, digest
from .restricted_capability import require
from .restricted_collector import PolicyDecision
from .rollout_storage import loads
from .session_checkpoint import source_guard
from .smoke_model import seed_runtime, from_json, encode, collate, parameter_hash
from .smoke_ppo import Sample, gae, update, evaluate_samples, state_hash, rng_state, restore_rng
from .batched_pilot import optimizer_for, gpu_memory
from .three_team_pilot_audit import validate_stream, optimizer_check
from .tactical_supervision import warm_start
from .tactical_teacher import TacticalTeacher
from .tactical_features import encode,for_model
from .tactical_model import TypedDexModel,TypedBank,migrate,optimizer_boundary
from .tactical_corrections import CorrectionSession, validate_corrections, audit_corrections


class ArgmaxBank(FastCoordinateBank):
    """A declared evaluation law, never a stochastic/PPO behavior alias."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.version = 'canonical-argmax-evaluation-v1:' + self.version

    def select_many(self, requests):
        result = {}; device = next(self.model.parameters()).device
        charts = [(key, canonical(actor)) for key, actor in requests]
        # Single-actor evaluation defines the law independent of padding and
        # near-tie rounding in a variable inference batch. This bounded ablation
        # is deliberately not the production stochastic inference path.
        for start in range(len(charts)):
            part = charts[start:start+1]
            with torch.no_grad():
                lp, values, _ = self.model(collate([encode(c.actor, self.model.config) for _, c in part], device))
            for i, (key, chart) in enumerate(part):
                candidate = int(lp[i].argmax())
                result[key] = PolicyDecision(chart.to_original[candidate], 0., float(values[i]), self.version)
        return result


class TacticalPopulation(Population):
    def __init__(self, models, rows, maximum_batch, dex, *, deterministic=False, optimized=True):
        self.models, self.rows, self.device = models, rows, next(models['learner'].parameters()).device
        self.special = {'heuristic': JointHeuristic(dex), 'variant': TacticalTeacher(dex, conservative=True)}
        self.selection_law = 'canonical-argmax-evaluation-v1' if deterministic else 'stochastic-v1'
        roles = {'learner'} | {r['opponent'] for r in rows}
        require(roles <= set(models) | set(self.special), 'Unknown tactical opponent')
        from .coordinate_policy import CoordinateBank
        self.banks = {k: (ArgmaxBank if deterministic and k == 'learner' else
            FastCoordinateBank if optimized else CoordinateBank)(v, rows, maximum_batch)
            for k, v in models.items() if k in roles}
        for k,v in models.items():
            if k in roles and isinstance(v,TypedDexModel):
                self.banks[k]=TypedBank(v,rows,maximum_batch,optimized=optimized,deterministic=deterministic and k=='learner')
        self.uniform = {}; self.specs = {r['id']: r for r in rows}
        require(len(self.specs) == len(rows), 'Duplicate tactical policy stream')

    def version(self, role):
        return self.special[role].version if role in self.special else self.banks[role].version

    def guard(self):
        for role, bank in self.banks.items():
            expected = ('canonical-argmax-evaluation-v1:' if self.selection_law != 'stochastic-v1' and role == 'learner' else '') + parameter_hash(self.models[role])
            require(bank.version == expected, 'Tactical behavior changed during collection')
            if hasattr(self.models[role],'check_static'):self.models[role].check_static()

    def select_many(self, requests):
        require(len({k for k, _ in requests}) == len(requests), 'Duplicate tactical request')
        result = {}
        for role, bank in self.banks.items():
            part = [(k, a) for k, a in requests if self.role(k) == role]
            if part: result.update(bank.select_many(part))
        for key, actor in requests:
            if self.role(key) in self.special: result[key] = self.special[self.role(key)].decision(actor)
        require(len(result) == len(requests), 'Unserved tactical actor')
        return result

    def state(self):
        return super().state() | {'selection_law': self.selection_law,
            'special_versions': {k: v.version for k, v in self.special.items()}}

    def restore(self, state):
        require(state['selection_law'] == self.selection_law
            and state['special_versions'] == {k: v.version for k, v in self.special.items()}, 'Tactical action law/opponent drift')
        super().restore(state)


class TacticalCollector(PopulationCollector):
    def __init__(self, pool, team_ids, models, rows, *, dex, training=False, deterministic=False):
        require(not training or not deterministic, 'Argmax evaluation cannot become PPO behavior')
        self.pool, self.team_ids, self.rows = pool, list(team_ids), rows
        self.maximum_batch = pool.m['design']['maximum_inference_batch']
        self.maximum_boundaries = pool.m['design']['maximum_boundaries']; self.training = training
        self.policy = TacticalPopulation(models, rows, self.maximum_batch, dex,
            deterministic=deterministic, optimized=pool.optimized)
        self.cursor, self.ticks, self.sessions, self.completed = 0, 0, {}, {}
        self._fill()

    def _fill(self):
        for index in range(self.pool.width):
            if index not in self.sessions and self.cursor < len(self.rows):
                row = self.rows[self.cursor]
                self.sessions[index] = CorrectionSession(self.pool, index, row,
                    [self.team_ids[t] for t in row['teams']], self.policy.versions(row),
                    self.maximum_boundaries, training=self.training)
                self.cursor += 1

    def tick(self):
        require(not self.done, 'Completed tactical collector')
        selected = self.policy.select_many([request for _, s in sorted(self.sessions.items())
                                            for request in s.requests()])
        for index, session in list(sorted(self.sessions.items())):
            session.advance(session.staged_decisions(selected))
            if session.game is not None:
                self.completed[session.spec['id']] = session.game
                del self.sessions[index]
        self.ticks += 1
        self._fill()

    def state(self):
        return super().state() | {'schema': 'tactical-population-collector-v1'}

    @classmethod
    def recover(cls, pool, models, state, dex):
        require(state['schema'] == 'tactical-population-collector-v1' and pool.width == state['width']
            and state['policy']['selection_law'] == 'stochastic-v1', 'Tactical recovery schema/law drift')
        obj = cls.__new__(cls)
        for key in ('team_ids', 'rows', 'maximum_batch', 'maximum_boundaries', 'training', 'cursor', 'ticks'):
            setattr(obj, key, state[key])
        obj.pool = pool
        require(type(obj.cursor) is int and 0 <= obj.cursor <= len(obj.rows)
            and len({r['id'] for r in obj.rows}) == len(obj.rows), 'Tactical recovery cursor')
        obj.policy = TacticalPopulation(models, obj.rows, obj.maximum_batch, dex, optimized=pool.optimized)
        obj.policy.restore(state['policy']); obj.completed = {r['id']: r['game'] for r in state['completed']}; obj.sessions = {}
        require(len(obj.completed) == len(state['completed']), 'Duplicate tactical completion')
        for row in state['sessions']:
            i, s = row['index'], row['state']
            require(type(i) is int and 0 <= i < pool.width and i not in obj.sessions
                and s['version'] == obj.policy.versions(s['spec']) and s['training'] == obj.training
                and s['maximum_boundaries'] == obj.maximum_boundaries
                and s['team_ids'] == [obj.team_ids[t] for t in s['spec']['teams']], 'Recovered tactical role/team drift')
            obj.sessions[i] = CorrectionSession.recover(pool, i, s)
        expected = {r['id']: r for r in obj.rows[:obj.cursor]}; active = [s.spec['id'] for s in obj.sessions.values()]
        require(len(active) == len(set(active)) and not set(active) & set(obj.completed)
            and set(active) | set(obj.completed) == set(expected)
            and all(s.spec == expected[s.spec['id']] and s.game is None for s in obj.sessions.values())
            and len(obj.sessions) == min(pool.width, len(obj.rows)-len(obj.completed))
            and all(g['complete'] and not g['truncated'] for g in obj.completed.values()), 'Lost/foreign tactical game')
        return obj


def initialize(m, seed, arm='control'):
    c = m['design']; seed_runtime(seed); device = c['device']
    if device == 'cuda':
        torch.cuda.set_per_process_memory_fraction(min(1., c['gpu_reserved_bytes']/c['maximum_cuda_processes'] /
            torch.cuda.get_device_properties(0).total_memory))
    ancestor = c['parent_seeds'][c['training_seeds'].index(seed)]
    models = {}; state = None
    for i, row in enumerate(m['parent_checkpoints']):
        model, saved = model_from_parent(m, row, device); models[f'prior-{i}'] = model
        if row['seed'] == ancestor: models['predecessor'] = model; state = saved
    require(state is not None and state['cursor'] == {'games': 4096, 'steps': 256}, 'Exact P3BO continuation ancestry')
    models['learner'] = copy.deepcopy(models['predecessor']).eval(); models['current'] = models['learner']
    optimizer = optimizer_for(models['learner'], m['learner']); optimizer.load_state_dict(state['optimizer'])
    optimizer_check(optimizer.state_dict(), m['learner'], 256)
    if arm == 'typed-teacher-mixed':
        models['learner'],optimizer=migrate(models['learner'],optimizer,m,seed);models['current']=models['learner']
        optimizer_boundary(optimizer,models['learner'],m['learner'],256)
    restore_rng(state['rng'])
    return models, optimizer, 256


def contract(m, proposal, seed, arm, *, diagnostic=False, warm=None):
    from .smoke_pilot import environment
    return {'schema': 'tactical-reference-session-v1', 'proposal': binding(Path(proposal)),
        'sources': m['sources'], 'source_digest': m['source_digest'], 'pool_sha256': digest(m['pool']),
        'seed': seed, 'arm': arm, 'representation': 'typed-public-dex-policy-residual-v1' if arm=='typed-teacher-mixed' else 'inherited-coordinate-model',
        'representation_contract': m['representation_contract'], 'runtime': environment(m['design']['device']),
        'request_correction_contract': m['request_correction_contract'],
        'diagnostic': diagnostic, 'warm_receipt': warm, 'dataset': m['dataset'],
        'objective_schedule': 'Separate teacher optimizer before PPO only;PPO moments inherited unchanged'}


def restore(path, models, optimizer, pool, ct, dex, *, config):
    source_guard(ct); r = archive.manifest(path)
    require(r['schema'] == 'population-checkpoint-v1' and r['contract'] == ct, 'Tactical checkpoint contract drift')
    state = torch.load(archive.checked(r['artifacts']['state.pt']), map_location='cpu', weights_only=True)
    require(state_hash(state) == r['state_sha256'] and state['contract'] == ct and state['cursor'] == r['cursor']
        and set(state['models']) == set(models), 'Tactical checkpoint state drift')
    for k, model in models.items():
        model.load_state_dict(state['models'][k], strict=True)
        if hasattr(model,'check_static'):model.check_static()
    require({k: parameter_hash(v) for k, v in models.items()} == r['versions'], 'Tactical checkpoint parameter drift')
    optimizer.load_state_dict(state['optimizer']); optimizer_boundary(optimizer,models['learner'],config,state['cursor']['steps'])
    collector = None if state['collector'] is None else TacticalCollector.recover(pool, models,
        loads(bytes(state['collector'].tolist())), dex)
    restore_rng(state['rng']); return collector, state['cursor']


def warm(folder, m, proposal, seed, models, ppo_optimizer, samples, *, diagnostic=False,arm='teacher-mixed'):
    folder.mkdir(); before = state_hash(ppo_optimizer.state_dict())
    supervised = optimizer_for(models['learner'], m['learner'])
    samples=for_model(samples,models['learner'])
    metrics = warm_start(models['learner'], supervised, samples, m['design'])
    require(state_hash(ppo_optimizer.state_dict()) == before, 'Teacher loss changed inherited PPO moments/steps')
    ct = contract(m, proposal, seed, arm, diagnostic=diagnostic)
    checkpoint.save(folder/'after', models, ppo_optimizer, None, ct, {'games': 0, 'steps': 256})
    torch.save(supervised.state_dict(), folder/'teacher-optimizer.pt')
    write_json(folder/'metrics.json', metrics)
    return seal(folder, {'schema': 'separate-tactical-warm-start-v1', 'proposal': binding(Path(proposal)),
        'seed': seed, 'arm':arm, 'migration':getattr(models['learner'],'migration',None), 'dataset': m['dataset'], 'metrics': metrics, 'ppo_optimizer_before': before,
        'ppo_optimizer_after': state_hash(ppo_optimizer.state_dict()), 'ppo_steps_added': 0,
        'teacher_optimizer_sha256': state_hash(supervised.state_dict()), 'teacher_optimizer_steps': metrics['optimizer_steps'],
        'primary_training_games': 0})


def pack_and_audit(models, pop, games, rows, config, *, for_ppo=True):
    require(len(games) == len(rows) > 0, 'Exact tactical batch required')
    require(not for_ppo or pop.selection_law == 'stochastic-v1', 'Deterministic evaluation is not on-policy PPO')
    groups = {k: [] for k in pop.banks}; samples = []; errors = {}
    for row, game in zip(rows, games, strict=True):
        validate_corrections(game)
        for side in range(2):
            role = pop.role((row['id'], side)); stream = validate_stream(game, side, pop.versions(row)[side])
            advantages, targets = gae([t['reward'] for t in stream], [t['old_value'] for t in stream],
                [t['terminated'] for t in stream], config['gamma'], config['gae_lambda'])
            for t, advantage, value_target in zip(stream, advantages, targets, strict=True):
                actor = from_json(t['actor'])
                if role in pop.special:
                    d = pop.special[role].decision(actor)
                    require((t['candidate'], t['old_log_probability'], t['old_value'], t['policy_version']) ==
                        (d.candidate, d.log_probability, d.value, d.version), 'Frozen actor-only opponent behavior drift')
                    continue
                chart = canonical(actor)
                encoded = encode(chart.actor, models[role].config)
                s = Sample(encoded, chart.to_canonical[t['candidate']], t['old_log_probability'], t['old_value'],
                    float(advantage) if role == 'learner' else 0., float(value_target) if role == 'learner' else 0.,
                    t['phase'], side, t['policy_version'])
                if role == 'learner' and pop.selection_law != 'stochastic-v1':
                    with torch.no_grad():
                        lp, value, _ = models[role](collate([encoded], pop.device))
                    require(int(lp[0].argmax()) == s.candidate and s.log_probability == 0.
                        and abs(float(value[0])-s.old_value) <= 5e-4, 'Argmax evaluation law/value drift')
                else:
                    groups[role].append(s)
                    if role == 'learner': samples.append(s)
    for role, part in groups.items():
        if not part: continue
        lp, v, _ = evaluate_samples(models[role], part, config['microbatch'])
        error = max(float(np.max(np.abs(lp-[s.log_probability for s in part]))),
            float(np.max(np.abs(v-[s.old_value for s in part]))))
        require(error <= 5e-4, 'Tactical behavior probability/value reproduction failed:' + role); errors[role] = error
    if for_ppo:
        require(samples and {s.version for s in samples} == {parameter_hash(models['learner'])}, 'Learner-only PPO version')
        n = 0
        for row, game in zip(rows, games, strict=True):
            stream = game['trajectories'][row['learner_side']]
            for i, t in enumerate(stream):
                expected = sum((config['gamma']*config['gae_lambda'])**(j-i) * (u['reward'] +
                    (0 if u['terminated'] else config['gamma']*stream[j+1]['old_value'])-u['old_value'])
                    for j, u in enumerate(stream[i:], i))
                require(abs(samples[n].advantage-expected) < 1e-9, 'Expanded tactical learner GAE mismatch'); n += 1
    return samples, errors


def rollout(folder, pool, models, optimizer, rows, m, ct, cursor, deadline, *, training=False, pause=False):
    folder.mkdir(); dex = archive.strict_json(archive.checked(m['dex']))
    batch = TacticalCollector(pool, pool.ids, models, rows, dex=dex, training=training)
    begin = time.perf_counter(); live = None
    if pause:
        for _ in range(2): batch.tick()
        require(batch.sessions and optimizer.state, 'Live tactical recovery needs pending games/nonempty moments')
        live = checkpoint.save(folder/'live', models, optimizer, batch, ct, cursor)
    games = batch.finish(deadline, failure_path=folder/'failure'); collection = time.perf_counter()-begin
    player_rng = population_rng(batch.policy); begin = time.perf_counter()
    writer = GameWriter(folder/'games', rows, parameter_hash(models['learner'])); writer.append(rows, games); records = writer.finish()
    serialization = time.perf_counter()-begin; del games; batch.completed = {}
    begin = time.perf_counter(); games = read_batch(folder/'games', rows, records)
    samples, errors = pack_and_audit(models, batch.policy, games, rows, m['learner'])
    correction_replays = audit_corrections(m, 'train', rows, games)
    packing = time.perf_counter()-begin; before = copy.deepcopy(models['learner']).eval(); begin = time.perf_counter()
    metrics = update(models['learner'], optimizer, samples, m['learner']); gradient = time.perf_counter()-begin
    begin = time.perf_counter(); audit = audit_update(metrics, samples, before, models['learner'], m['learner'])
    audit_seconds = time.perf_counter()-begin
    next_cursor = {'games': cursor['games']+len(rows), 'steps': cursor['steps']+metrics['optimizer_steps']}
    ck = checkpoint.save(folder/'after', models, optimizer, None, ct, next_cursor)
    r = {'games': len(rows), 'boundaries': sum(g['boundaries'] for g in games), 'samples': len(samples),
        'learning': metrics, 'update_audit': audit, 'behavior_errors': errors, 'target': target(models, optimizer, player_rng),
        'hashes': [r['storage']['sha256'] for r in records], 'checkpoint': binding(ck), 'cursor': next_cursor,
        'live': None if live is None else binding(live), 'primary_training_credit': len(rows) if training else 0,
        'reference_correction_replays': correction_replays,
        'gpu_peak': gpu_memory(m['design']['device']), 'gpu_reserved_limit': m['design']['gpu_reserved_bytes'],
        'timing': {'collection': collection, 'serialization': serialization, 'packing_and_behavior_audit': packing,
            'optimizer': gradient, 'boundary_audit': audit_seconds}}
    write_json(folder/'rollout.json', r); return r


def audit_round(folder, m, models, optimizer, ct, rows, before, prior_steps, dex):
    # Extra auditor-only config is not part of the sealed session contract.
    def load_boundary(path):
        r = archive.manifest(path); require(r['contract'] == ct, 'Audited tactical contract drift')
        state = torch.load(archive.checked(r['artifacts']['state.pt']), map_location='cpu', weights_only=True)
        require(state_hash(state) == r['state_sha256'] and state['contract'] == ct and state['cursor'] == r['cursor']
            and set(state['models']) == set(models), 'Audited state drift')
        for k, v in models.items():
            v.load_state_dict(state['models'][k], strict=True)
            if hasattr(v,'check_static'):v.check_static()
        require({k: parameter_hash(v) for k, v in models.items()} == r['versions'], 'Audited model state drift')
        optimizer.load_state_dict(state['optimizer']); restore_rng(state['rng']); return state['cursor']
    cursor = load_boundary(before); optimizer_boundary(optimizer,models['learner'],m['learner'],prior_steps)
    records = checked_index(folder/'games', rows); games = read_batch(folder/'games', rows, records)
    pop = TacticalPopulation(models, rows, m['design']['maximum_inference_batch'], dex)
    samples, _ = pack_and_audit(models, pop, games, rows, m['learner']); old = copy.deepcopy(models['learner']).eval()
    r = archive.strict_json(folder/'rollout.json')
    require(r.get('reference_correction_replays', {'games': 0, 'corrections': 0, 'boundaries': 0}) ==
            audit_corrections(m, 'train', rows, games), 'Reference correction audit receipt drift')
    require(r['hashes'] == [x['storage']['sha256'] for x in records] and r['samples'] == len(samples)
        and r['games'] == len(rows) and r['boundaries'] == sum(g['boundaries'] for g in games)
        and r['learning']['parameter_before'] == parameter_hash(old)
        and r['primary_training_credit'] == (0 if ct['diagnostic'] else len(rows)), 'Tactical rollout receipt drift')
    for row, game in zip(rows, games, strict=True):
        for side, stream in enumerate(game['trajectories']):
            role = pop.role((row['id'], side))
            if role in pop.special: continue
            gen = pop.banks[role].generators[(row['id'], side)]
            for t in stream:
                a = t['actor']; n = len(a['preview_orders'] if a['phase'] == 'preview' else a['pairs'])
                torch.multinomial(torch.ones(n, device=pop.device), 1, generator=gen)
    require(population_rng(pop) == r['target']['player_rng'], 'Tactical RNG advancement mismatch')
    next_cursor = load_boundary(folder/'after/run-manifest.json')
    require(next_cursor == r['cursor'] == {'games': cursor['games']+len(rows),
        'steps': prior_steps+r['learning']['optimizer_steps']}, 'Tactical PPO cursor drift')
    optimizer_boundary(optimizer,models['learner'],m['learner'],next_cursor['steps'])
    checked = audit_update(r['learning'], samples, old, models['learner'], m['learner'])
    require(checked == r['update_audit'] and r['target']['optimizer'] == state_hash(optimizer.state_dict())
        and r['target']['global_rng'] == state_hash(rng_state())
        and r['target']['versions'] == {k: parameter_hash(v) for k, v in models.items()}
        and all(parameter_hash(models[f'prior-{i}']) == row['parameters'] for i, row in enumerate(m['parent_checkpoints']))
        and parameter_hash(models['current']) == parameter_hash(models['learner']), 'Tactical frozen state/update drift')
    return checked, next_cursor
