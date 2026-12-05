"""Bounded exact-three-team integration; never issues admission or scaling.

ReferenceAdapter and collector measurement mechanics retain the frozen two-team
validator design. The schedule and explicitly versioned capability/backend are
new; the old source remains byte-identical.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys
import time
import platform
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.doubles.selfplay import archival_contract as archive
from src.doubles.selfplay.campaign_preparation import binding, fresh_output, seal
from src.doubles.selfplay.general_observation import project_actor
from src.doubles.selfplay.provenance import digest, write_json
from src.doubles.selfplay.reference_env import ReferencePool
from src.doubles.selfplay.three_team_capability import ThreeTeamCapability as RestrictedCapability
from src.doubles.selfplay.restricted_capability import require
from src.doubles.selfplay.restricted_collector import UniformPolicy, collect_game
from src.doubles.selfplay.training_adapter import LearnerView, StepResult, immutable_actor
from src.doubles.selfplay.three_team_adapter import ThreeTeamTrainingPool as RestrictedTrainingPool
from src.doubles.selfplay.diversity_coverage_execution import source_guard
from src.doubles.selfplay.engine_validation import verify_engine_manifest
from src.doubles.selfplay.restricted_capability import runtime_binding


class ReferenceAdapter:
    """Benchmark/test harness only. Never used by the native training adapter."""
    def __init__(self, capability):
        self.capability = capability
        self.dex = archive.strict_json(Path(archive.strict_json(capability.build_path)['artifacts']['dex.json']['path']))
        build = archive.strict_json(capability.build_path)
        self.pool = ReferencePool(Path(build['engine_root']),Path(build['engine']['manifest_path']))
        self.ids, self.actors, self.tokens, self.episodes, self.snapshots = {}, {}, {}, {}, {}

    def _read(self, index, views):
        self.actors[index] = tuple(immutable_actor(project_actor(v,self.dex)) for v in views)
        return self.views(index)

    def views(self,index):
        return tuple(LearnerView(a,self.episodes[index],s,self.tokens[index]) for s,a in enumerate(self.actors[index]))

    def reset_validation(self,index,team_ids,seed,*,information_mode='cts',permutations=None):
        selectors = self.capability.validate_reset(team_ids,information_mode)
        orders = permutations or [list(range(6)),list(range(6))]
        runtime = [self.capability._corpus.runtime_team(team_ids[s]) for s in range(2)]
        teams = [[runtime[s][i] for i in orders[s]] for s in range(2)]
        if index in self.ids:
            self.pool.call({'op':'close','id':self.ids[index]})
        env_id = uuid4().hex
        result = self.pool.call(self.pool.reset_operation(env_id,teams,seed,information_mode=information_mode))
        self.ids[index], self.tokens[index], self.episodes[index] = env_id, uuid4().hex, uuid4().hex
        return self._read(index,result['views'])

    def step(self,index,choices):
        wire = []
        for actor, choice in zip(self.actors[index],choices,strict=True):
            if choice is None:
                wire.append(None)
            else:
                require(choice.ticket == self.tokens[index] and choice.revision == actor.revision,'Stale reference harness choice')
                value = {'decision_id':str(actor.revision)}
                if actor.phase == 'preview':
                    value['order'] = ['r'+str(i) for i in actor.preview_orders[choice.candidate].tolist()]
                else:
                    value['codes'] = actor.pairs[choice.candidate].tolist()
                wire.append(value)
        result = self.pool.step(self.ids[index],wire)
        require(result['accepted'],'Reference rejected matched legal choice')
        views = self._read(index,result['views'])
        terminal = all(v.actor.phase == 'terminal' for v in views)
        return StepResult(views,tuple(result['rewards']),terminal,False,'battle-ended' if terminal else None)

    def administrative_cutoff(self,index,reason):
        return StepResult(self.views(index),(0,0),False,True,None,reason)

    def snapshot_trusted(self,index):
        token = uuid4().hex
        self.snapshots[token] = (self.pool.snapshot_trusted(self.ids[index]),self.episodes[index])
        return token

    def restore_trusted(self,index,snapshot):
        state, episode = self.snapshots[snapshot]
        result = self.pool.restore_trusted(self.ids[index],state)
        self.tokens[index], self.episodes[index] = uuid4().hex, episode
        return self._read(index,[{'observation':v.observation.data,'request':v.request.data} for v in result])

    def release_snapshot(self,snapshot):
        del self.snapshots[snapshot]

    def close(self):
        self.pool.close()


def schedule(games):
    require(type(games) is int and 18 <= games <= 72 and games % 18 == 0,
            '18..72 games, balanced across all nine pairings and CTS/OTS')
    rng = random.Random(2026102501)
    return [{'id':i, 'teams':[(i%9)//3,i%3], 'mode':('cts','ots')[(i//9)%2],
        'seed':[rng.randrange(65536) for _ in range(4)],
        'permutations':[rng.sample(list(range(6)),6) for _ in range(2)],
        'policy_seeds':[rng.randrange(2**32),rng.randrange(2**32)],'cap':512}
        for i in range(games)]


def differential(capability, rows):
    reference = ReferenceAdapter(capability)
    counts = {'complete_games':0,'boundaries':0,'actor_sides':0,'owned_restores':0,
              'phases':{},'errors':0,'games':[]}
    try:
        with RestrictedTrainingPool(capability,width=1) as native:
            for row in rows:
                ids = [capability.team_ids[t] for t in row['teams']]
                args = {'information_mode':row['mode'],'permutations':row['permutations']}
                n = native.reset_validation(0,ids,row['seed'],**args)
                r = reference.reset_validation(0,ids,row['seed'],**args)
                rng = random.Random(row['policy_seeds'][0]);trace=[]
                for boundary in range(row['cap']):
                    require([v.actor.as_json() for v in n] == [v.actor.as_json() for v in r],
                            'Live adapter/reference actor mismatch: '+str((row['id'],boundary)))
                    counts['actor_sides'] += 2
                    if boundary % 7 == 0:
                        ns, rs = native.snapshot_trusted(0), reference.snapshot_trusted(0)
                        n = native.restore_trusted(0,ns);r = reference.restore_trusted(0,rs)
                        native.release_snapshot(ns);reference.release_snapshot(rs)
                        require([v.actor.as_json() for v in n] == [v.actor.as_json() for v in r],'Restored actor mismatch')
                        counts['owned_restores'] += 1
                    indices = [rng.randrange(v.action_count) if v.action_count else None for v in n]
                    for v in n:
                        counts['phases'][v.actor.phase] = counts['phases'].get(v.actor.phase,0)+1
                    nr = native.step(0,[v.select(i) if i is not None else None for v,i in zip(n,indices)])
                    rr = reference.step(0,[v.select(i) if i is not None else None for v,i in zip(r,indices)])
                    require((nr.rewards,nr.terminated,nr.truncated)==(rr.rewards,rr.terminated,rr.truncated),'Live reward/end mismatch')
                    counts['boundaries'] += 1
                    trace.append({'boundary':boundary,'candidate_indices':indices,'next_actor_sha256':digest([v.actor.as_json() for v in nr.views]),'rewards':list(nr.rewards),'terminated':nr.terminated})
                    n,r = nr.views,rr.views
                    if nr.terminated:
                        require([v.actor.as_json() for v in n] == [v.actor.as_json() for v in r],'Terminal actor mismatch')
                        counts['actor_sides'] += 2;counts['complete_games'] += 1
                        counts['games'].append({'id':row['id'],'teams':row['teams'],'mode':row['mode'],'boundaries':boundary+1,'trace':trace,'trace_sha256':digest(trace),'rewards':list(nr.rewards)})
                        break
                else:
                    raise ValueError('Live differential cap reached; do not count it as a complete game')
    finally:
        reference.close()
    return counts


def stable_rollout(game):
    # Only orchestration identity is normalized. Hashing is read-only; copying
    # millions of nested context integers obscures environment/collector cost.
    return dict(game,trajectories=[[{k:v for k,v in row.items() if k!='episode'}
                for row in rows] for rows in game['trajectories']])


def quantiles(values):
    values=sorted(values)
    return {key:values[min(len(values)-1,int((len(values)-1)*fraction))]
            for key,fraction in [('p50',.5),('p95',.95),('p99',.99)]}


class TimedPool:
    def __init__(self,pool):
        self.pool=pool;self.times={}

    def __getattr__(self,name):
        operation=getattr(self.pool,name)
        def timed(*args,**kwargs):
            begin=time.perf_counter()
            try:return operation(*args,**kwargs)
            finally:self.times.setdefault(name,[]).append(time.perf_counter()-begin)
        return timed


def benchmark(capability,rows):
    import psutil
    results = []
    with RestrictedTrainingPool(capability,width=2) as native:
        reference = ReferenceAdapter(capability)
        try:
            for trial,name in enumerate(('native','reference','reference','native')):
                pool=TimedPool(native if name=='native' else reference)
                begin = time.perf_counter();summaries=[];bounds=decisions=snapshots=0;rss=psutil.Process().memory_info().rss
                game_times=[]
                for row in rows:
                    game_begin=time.perf_counter()
                    game = collect_game(pool,0,[capability.team_ids[t] for t in row['teams']],row['seed'],
                        [UniformPolicy(s) for s in row['policy_seeds']],information_mode=row['mode'],
                        permutations=row['permutations'],maximum_boundaries=row['cap'],snapshot_stride=8)
                    require(game['complete'],'Collector cutoff is not a complete benchmark game')
                    summaries.append(digest(stable_rollout(game)))
                    game_times.append(time.perf_counter()-game_begin)
                    bounds += game['boundaries'];decisions += game['actor_decisions'];snapshots += game['owned_snapshots']
                    rss = max(rss,psutil.Process().memory_info().rss)
                elapsed = time.perf_counter()-begin
                results.append({'backend':name,'trial':trial,'seconds':elapsed,'complete_games':len(rows),'boundaries':bounds,
                    'actor_decisions':decisions,'owned_snapshots':snapshots,'maximum_sampled_parent_rss_bytes':rss,
                    'games_per_second':len(rows)/elapsed,'boundaries_per_second':bounds/elapsed,
                    'trajectory_sha256':digest(summaries),'trajectory_hashes':summaries,'game_latency_seconds':quantiles(game_times),
                    'operations':{k:{'calls':len(v),'seconds':sum(v),'latency_seconds':quantiles(v)} for k,v in pool.times.items()}})
        finally:
            reference.close()
    require(len({r['trajectory_sha256'] for r in results})==1,'Matched collector trajectory differs')
    return results


def run(path,sha,out,games):
    out = fresh_output(out)
    capability = RestrictedCapability(path,sha)
    rows = schedule(games)
    out.mkdir()
    write_json(out/'schedule.json',rows)
    checked = differential(capability,rows)
    measured = benchmark(capability,rows)
    write_json(out/'differential.json',checked);write_json(out/'benchmark.json',measured)
    # Startup verification is insufficient for a standalone acceptance artifact.
    # Check the same closure and engine again before sealing; keep these audit
    # costs outside both backends' identically scoped collector timers.
    source_guard(capability._document)
    build=archive.strict_json(capability.build_path)
    verify_engine_manifest(Path(build['engine']['manifest_path']),Path(build['engine_root']))
    capability.guard()
    require(capability._document['runtime']==runtime_binding(),'Execution environment changed during validation')
    closing={'source_digest':capability._document['source_digest'],'source_count':len(capability._document['sources']),
             'checked_before_and_after':True,'engine':build['engine'],'capability':binding(Path(path))}
    write_json(out/'closing-guards.json',closing)
    return seal(out,{'schema':'restricted-three-team-adapter-validation-v1','capability':binding(Path(path)),
        'schedule':binding(out/'schedule.json'),'differential':checked,'benchmark':measured,'source_verification':closing,
        'same_workload_speedup':sum(r['seconds'] for r in measured if r['backend']=='reference')/sum(r['seconds'] for r in measured if r['backend']=='native'),
        'included':'Resets with corpus guard, complete native/reference actors and legal candidates, policy selection, exact action mapping, full games, rewards, per-player transition packing, owned clone/restores and Python transfer; canonical trajectory hashes',
        'excluded':'Certificate/build/process startup and closing source/engine checks; neural inference, optimization and league; uniform diagnostic selector only; sequential CPU, alternating backend order. Actual CLI wall time is captured separately.',
        'host':{'platform':platform.platform(),'processor':platform.processor(),'logical_cpus':__import__('os').cpu_count(),
                'physical_cpus':__import__('psutil').cpu_count(logical=False),'total_ram_bytes':__import__('psutil').virtual_memory().total,
                'collector_lanes':1,'pool_width':2,'cuda_used':False},
        'admitted_teams':0,'training_admitted':False,'strength':'unmeasured'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capability',type=Path,required=True)
    parser.add_argument('--sha256',required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--games',type=int,default=18)
    args = parser.parse_args()
    print(run(args.capability,args.sha256,args.out,args.games))
