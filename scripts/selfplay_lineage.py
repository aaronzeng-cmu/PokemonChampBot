"""Train a new, independent P3BS-style lineage from scratch with the original stage recipes (p3bm -> p3bo -> p3bs).

Each stage reuses the archived stage code unchanged and differs from the originals only in its seed and schedule:
  p3bm  three-team native learner from seeded initialization (P3BL proposal-03 design, latest arm, 64 rounds)
  p3bo  diverse continuation from that P3BM final (P3BO proposal design, 64 rounds, self-play rows)
  p3bs  typed migration, tactical-teacher warm start on the cohort's own P3BO training states, then 24 PPO rounds
The campaign evaluation suites, recovery replays and approval wrappers are omitted. A cohort is three lineages:
as in the original P3BS, each lineage's PPO samples the cohort's three P3BO finals as `prior-0..2`.
Run every stage under tmp/selfplay-m4-lineage-calibration-01/launch-env.sh: the sealed stacks bind the launch
environment's inherited keys. Round 0 of P3BM and P3BO reproduces the archived campaigns exactly (calibration).
"""
import argparse
import copy
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.doubles.selfplay import archival_contract as archive, experiment_checkpoint as checkpoint  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output, seal  # noqa: E402
from src.doubles.selfplay.provenance import digest, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402
from src.doubles.selfplay.smoke_model import parameter_hash  # noqa: E402

P3BM_PROPOSAL = ROOT/'tmp/selfplay-p3bl-experiment-proposal-03/run-manifest.json'
P3BO_RUN = ROOT/'tmp/selfplay-diverse-runs/4b96c724a68646b6ae18a7c91829510e/run-manifest.json'
RECIPE = {'schema':'independent-p3bs-lineage-v1','p3bm':{'arm':'latest','rounds':64},'p3bo':{'rounds':64},
          'p3bs':{'arm':'typed-teacher-mixed','rounds':24},'omitted':'campaign evaluations, recovery replays, approvals'}


def p3bm(seed, out, rounds=None):
    """New-seed P3BM latest arm; identical loop to learning_experiment.execute's training rounds."""
    from src.doubles.selfplay import learning_experiment as LE
    from src.doubles.selfplay.experiment_design import opponents, schedule
    from src.doubles.selfplay.experiment_population import PopulationCollector, learner_samples
    from src.doubles.selfplay.batched_pilot import optimizer_for, write_games
    from src.doubles.selfplay.smoke_pilot import environment
    from src.doubles.selfplay.smoke_ppo import update
    out = fresh_output(out); out.mkdir(parents=True); started = time.perf_counter()
    m = archive.manifest(P3BM_PROPOSAL); c = m['design']; arm = RECIPE['p3bm']['arm']
    n = RECIPE['p3bm']['rounds'] if rounds is None else rounds; g = c['games_per_rollout']
    rows = opponents(schedule(seed, 'train', g*RECIPE['p3bm']['rounds']), arm, c['population_weights'])
    _, _, _, cap, adm, _, _, _ = LE.assets()
    models = LE.make_models(m, seed); optimizer = optimizer_for(models['learner'], m['learner']); steps = 0; log = []
    ct = {'schema':'population-learning-contract-v1','proposal':binding(P3BM_PROPOSAL),'sources':m['sources'],
          'source_digest':m['source_digest'],'training_seed':seed,'arm':arm,'runtime':environment(c['device']),
          'team_ids':m['team_ids'],'design':c,'lineage':RECIPE['schema']}
    write_json(out/'contract.json', ct)
    with LE.ThreeTeamTrainingPool(cap, c['pool_width'], admission=adm) as pool:
        for i in range(n):
            part = rows[i*g:(i+1)*g]
            batch = PopulationCollector(pool, cap.team_ids, models, part, maximum_batch=c['maximum_inference_batch'],
                                        maximum_boundaries=c['maximum_boundaries'], training=True)
            t = time.perf_counter(); games = batch.finish(float('inf')); collection = time.perf_counter()-t
            receipts = write_games(out/f'round-{i}', part, games, parameter_hash(models['learner']))
            samples = learner_samples(games, part, batch.policy, m['learner'])
            models['previous'] = copy.deepcopy(models['learner']).eval()
            learning = update(models['learner'], optimizer, samples, m['learner']); steps += learning['optimizer_steps']
            log.append({'round':i,'games':len(games),'samples':len(samples),'collection_seconds':collection,
                        'hashes':[r['storage']['sha256'] for r in receipts],'parameter_after':learning['parameter_after']})
            print(f'p3bm {seed} round {i} steps={steps} {time.perf_counter()-started:.0f}s', flush=True)
            del games, samples, batch
    final = checkpoint.save(out/'final', models, optimizer, None, ct, {'round':n,'games':n*g,'steps':steps})
    write_json(out/'rounds.json', log)
    return seal(out, {'schema':'independent-lineage-p3bm-v1','recipe':RECIPE,'seed':seed,'rounds':n,'steps':steps,
                      'final_checkpoint':binding(final),'parameters':parameter_hash(models['learner']),
                      'seconds':time.perf_counter()-started})


def p3bo_manifest(seed, parent):
    """The P3BO proposal with this lineage's seed, parent and schedule substituted in memory."""
    from src.doubles.selfplay.diverse_design import contexts
    rm = archive.manifest(P3BO_RUN); m = copy.deepcopy(archive.manifest(Path(rm['proposal']['path'])))
    pm = archive.manifest(Path(parent)/'run-manifest.json')
    # The admitted pool binds a three-seed design; the lineage takes the first slot and keeps the shape.
    d = m['design']
    m['design'] = d | {'training_seeds':[seed]+d['training_seeds'][1:],'parent_seeds':[pm['seed']]+d['parent_seeds'][1:]}
    m['parent_checkpoints'] = [{'seed':pm['seed'],'arm':'latest','checkpoint':pm['final_checkpoint'],'parameters':pm['parameters']}] +         [r for r in m['parent_checkpoints'] if r['seed'] != d['parent_seeds'][0]]
    rows = contexts(seed, 'train', m['pool']['selected']['train'], m['design']['games_per_seed'])
    return m, rm, {str(seed):{'train':rows}}


def p3bo(seed, parent, cohort, rounds=None):
    """New-seed P3BO continuation into the cohort root; identical rounds to diverse_campaign.execute (self-play rows)."""
    from src.doubles.selfplay.diverse_campaign import contract
    from src.doubles.selfplay.diverse_design import load_corpora, opponent_rows
    from src.doubles.selfplay.diverse_learning import initialize, rollout
    from src.doubles.selfplay.diverse_scope import DiversePool
    cohort = Path(cohort).resolve(); cohort.mkdir(parents=True, exist_ok=True); started = time.perf_counter()
    require(not (cohort/'run-manifest.json').exists(), 'Cohort already sealed')
    folder = cohort/str(seed); folder.mkdir()
    m, rm, sched = p3bo_manifest(seed, parent); c = m['design']; proposal = Path(rm['proposal']['path'])
    write_json(folder/'schedule.json', sched)
    n = RECIPE['p3bo']['rounds'] if rounds is None else rounds; g = c['games_per_rollout']
    models, optimizer, prior = initialize(m, seed); ct = contract(m, proposal, seed) | {'lineage':RECIPE['schema']}
    cursor = {'games':0,'steps':prior}; rounds_ = []
    with DiversePool(m, binding(proposal), load_corpora(m), archive.checked(m['build']), width=c['pool_width'],
                     admission=rm['integration'], optimized=True) as pool:
        for i in range(n):
            rows = opponent_rows(sched[str(seed)]['train'][i*g:(i+1)*g], 'current')
            r = rollout(folder/f'round-{i}', pool, m['pool']['selected']['train'], models, optimizer, rows, m, ct, cursor,
                        float('inf'), training=True)
            cursor = r['cursor']; rounds_.append(r)
            print(f'p3bo {seed} round {i} steps={cursor["steps"]} {time.perf_counter()-started:.0f}s', flush=True)
    write_json(folder/'rounds.json', rounds_)
    write_json(folder/'lineage.json', {'schema':'independent-lineage-p3bo-v1','recipe':RECIPE,'seed':seed,
        'parent':binding(Path(parent)/'run-manifest.json'),'rounds':n,'cursor':cursor,'final_checkpoint':rounds_[-1]['checkpoint'],
        'parameters':parameter_hash(models['learner']),'seconds':time.perf_counter()-started})
    return folder/'lineage.json'


def seal_cohort(cohort, seeds):
    """Seal the cohort root over its P3BO runs and merge their schedules (the teacher dataset reads this root)."""
    cohort = Path(cohort).resolve(); info, sched = {}, {}
    for s in seeds:
        info[str(s)] = json.loads((cohort/str(s)/'lineage.json').read_text())
        sched |= json.loads((cohort/str(s)/'schedule.json').read_text())
    write_json(cohort/'schedule.json', sched)
    return seal(cohort, {'schema':'independent-lineage-cohort-p3bo-v1','recipe':RECIPE,'seeds':list(seeds),'lineages':info})


def p3bs_manifests(cohort, p3bs_seeds, overrides=None):
    """P3BS proposal and its P3BO base with this cohort's seeds, finals, schedule and result substituted in memory."""
    from src.doubles.selfplay.competence_assets import PROPOSAL
    cohort = Path(cohort).resolve(); cm = archive.manifest(cohort/'run-manifest.json'); p3bo_seeds = cm['seeds']
    m = copy.deepcopy(archive.manifest(PROPOSAL)); d = m['design']
    m['design'] = d | {'training_seeds':list(p3bs_seeds),'parent_seeds':list(p3bo_seeds)} | (overrides or {})
    m['parent_checkpoints'] = [{'seed':b,'checkpoint':cm['lineages'][str(b)]['final_checkpoint'],
                                'parameters':cm['lineages'][str(b)]['parameters']} for b in p3bo_seeds]
    m['base_result'] = binding(cohort/'run-manifest.json')
    rm = archive.manifest(P3BO_RUN); base = copy.deepcopy(archive.manifest(Path(rm['proposal']['path'])))
    base['schedule'] = binding(cohort/'schedule.json')
    base['design'] = base['design'] | {'training_seeds':list(p3bo_seeds)}
    return m, base


def dataset(cohort, p3bs_seeds, out, overrides=None):
    from src.doubles.selfplay.tactical_supervision import build_dataset
    m, base = p3bs_manifests(cohort, p3bs_seeds, overrides)
    return build_dataset(Path(out), m, base, Path(cohort).resolve())


def p3bs(seed, cohort, p3bs_seeds, data, out, rounds=None, overrides=None):
    """Typed migration, tactical-teacher warm start, then the typed-teacher-mixed PPO rounds (tactical_campaign.execute)."""
    from src.doubles.selfplay import tactical_learning
    from src.doubles.selfplay.competence_assets import PROPOSAL
    from src.doubles.selfplay.diverse_design import contexts
    from src.doubles.selfplay.pikapro_env import pikapro_tactical_pool
    from src.doubles.selfplay.preview_study import assets
    from src.doubles.selfplay.rollout_storage import loads
    from src.doubles.selfplay.tactical_campaign import session_contract
    from src.doubles.selfplay.tactical_protocol import treatment_rows
    from src.doubles.selfplay.tactical_supervision import pack_labels
    from scripts.selfplay_train_loop import pikapro_corrections
    out = fresh_output(out); out.mkdir(parents=True); started = time.perf_counter()
    m, base = p3bs_manifests(cohort, p3bs_seeds, overrides); arm = RECIPE['p3bs']['arm']; c = m['design']
    m['dataset'] = binding(Path(data)/'run-manifest.json'); d = archive.manifest(Path(data)/'run-manifest.json')
    labels = [row for chunk in d['chunks'] for row in loads(archive.checked(chunk).read_bytes())]
    samples = pack_labels(labels, m['learner']['model']); del labels
    _, _, _, corpora = assets(open_corpora=True)
    models, optimizer, steps = tactical_learning.initialize(m, seed, arm)
    tactical_learning.warm(out/'warm', m, PROPOSAL, seed, models, optimizer, samples, arm=arm)
    ct = session_contract(m, PROPOSAL, seed, arm, out, False) | {'lineage':RECIPE['schema']}
    rows = contexts(seed, 'tactical-train-'+arm, m['pool']['selected']['train'], c['games_per_seed_arm'])
    rows = treatment_rows([dict(r, mixture_key=digest(['tactical-mixture-allocation-v1', seed, r['id']])) for r in rows], arm, c)
    tactical_learning.audit_corrections = pikapro_corrections
    n = RECIPE['p3bs']['rounds'] if rounds is None else rounds; cursor = {'games':0,'steps':steps}; log = []
    pool = pikapro_tactical_pool(m, binding(PROPOSAL), corpora, purpose='train')
    try:
        for i in range(n):
            r = tactical_learning.rollout(out/f'round-{i}', pool, models, optimizer, rows[64*i:64*(i+1)], m, ct, cursor, float('inf'))
            cursor = r['cursor']; log.append({x:r[x] for x in ('games','samples','learning','timing','checkpoint','cursor')})
            print(f'p3bs {seed} round {i} steps={cursor["steps"]} {time.perf_counter()-started:.0f}s', flush=True)
    finally:
        pool.close()
    write_json(out/'rounds.json', log)
    return seal(out, {'schema':'independent-lineage-p3bs-v1','recipe':RECIPE,'seed':seed,'cohort':binding(Path(cohort).resolve()/'run-manifest.json'),
                      'dataset':m['dataset'],'rounds':n,'cursor':cursor,'final_checkpoint':log[-1]['checkpoint'],
                      'contract':ct,'parameters':parameter_hash(models['learner']),'seconds':time.perf_counter()-started})


def main():
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest='stage', required=True)
    c = sub.add_parser('p3bm'); c.add_argument('--seed', required=True, type=int); c.add_argument('--out', required=True, type=Path)
    c.add_argument('--rounds', type=int)
    c = sub.add_parser('p3bo'); c.add_argument('--seed', required=True, type=int); c.add_argument('--parent', required=True, type=Path)
    c.add_argument('--cohort', required=True, type=Path); c.add_argument('--rounds', type=int)
    c = sub.add_parser('cohort'); c.add_argument('--cohort', required=True, type=Path); c.add_argument('--seeds', required=True, type=int, nargs=3)
    c = sub.add_parser('dataset'); c.add_argument('--cohort', required=True, type=Path); c.add_argument('--p3bs-seeds', required=True, type=int, nargs=3)
    c.add_argument('--out', required=True, type=Path)
    c = sub.add_parser('p3bs'); c.add_argument('--seed', required=True, type=int); c.add_argument('--cohort', required=True, type=Path)
    c.add_argument('--p3bs-seeds', required=True, type=int, nargs=3); c.add_argument('--data', required=True, type=Path)
    c.add_argument('--out', required=True, type=Path); c.add_argument('--rounds', type=int)
    a = p.parse_args()
    if a.stage == 'p3bm':
        print(p3bm(a.seed, a.out, a.rounds))
    elif a.stage == 'p3bo':
        print(p3bo(a.seed, a.parent.resolve(), a.cohort, a.rounds))
    elif a.stage == 'cohort':
        print(seal_cohort(a.cohort, a.seeds))
    elif a.stage == 'dataset':
        print(dataset(a.cohort, a.p3bs_seeds, a.out))
    else:
        print(p3bs(a.seed, a.cohort, a.p3bs_seeds, a.data.resolve(), a.out, a.rounds))


if __name__ == '__main__':
    main()
