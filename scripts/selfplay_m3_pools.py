"""Milestone 3: does a broader training pool win more battles? (prepare -> train x6 -> evaluate)

prepare   Freeze the design: nested 128-family candidate pool (the historical 32 teams plus one
          team from each of 96 more training families), 32 fresh development families for evaluation,
          matched training rows per ancestry and arm, evaluation rows, gates and budget.
train     One ancestry and arm: PPO from the P3BS final checkpoint on Pikapro for the frozen rounds.
evaluate  Parent, control and candidate against the original heuristic on the same fresh development
          contexts (pinned reference engine), with crossed-family and ancestry intervals and roadmap gates.
"""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.doubles.selfplay import archival_contract as archive, tactical_learning  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output, seal  # noqa: E402
from src.doubles.selfplay.competence_assets import PROPOSAL, stage_models  # noqa: E402
from src.doubles.selfplay.defensive_pilot import collect, store_games  # noqa: E402
from src.doubles.selfplay.diverse_design import contexts  # noqa: E402
from src.doubles.selfplay.pikapro_env import pikapro_tactical_pool  # noqa: E402
from src.doubles.selfplay.preview_study import assets  # noqa: E402
from src.doubles.selfplay.protect_branches import family_interval  # noqa: E402
from src.doubles.selfplay.provenance import digest, file_hash, write_json  # noqa: E402
from src.doubles.selfplay.smoke_model import parameter_hash  # noqa: E402
from src.doubles.selfplay.tactical_protocol import TacticalPool  # noqa: E402

PLAN = ROOT/'tmp/selfplay-p3cc-play-01/basis/run-manifest.json'
DESIGN = {'schema':'m3-broader-pool-design-v1','rounds':24,'games_per_round':64,'epochs':2,'candidate_families':128,
          'evaluation_families':32,'evaluation_contexts_per_ancestry':192,'secondary_contexts_per_ancestry':64,
          'opponent_cycle':{'current':40,'heuristic':12,'prior-0':4,'prior-1':4,'prior-2':4},
          'training_engine':'pikapro-0.2.0','evaluation_engine':'pinned reference',
          'primary':{'contrast':'candidate - control vs original heuristic','gain':.05,'lower95':0.,'positive_ancestries':2,
                     'ancestry_floor':-.05,'over_parent':0.},
          'secondary':{'opponent':'variant','gain':.02,'lower95':-.05,'positive_ancestries':2,'ancestry_floor':-.05},
          'budget_minutes':120}
SOURCES = ['scripts/selfplay_m3_pools.py','scripts/selfplay_train_loop.py','src/doubles/selfplay/pikapro_env.py',
           'scripts/pikapro_view_bridge.js','src/doubles/selfplay/tactical_learning.py']


def typeless(models):
    """Encode Showdown's typeless "???" as no type (code 0, the existing padding; real types are 1-20).

    The frozen P3BS encoder (bound by the accepted asset contract) has no entry for it, so a state with
    a typeless creature crashed encoding on either engine. Every previously encodable state is unchanged.
    """
    for model in models.values():
        codec = getattr(model, 'config', {}).get('public_dex_codec')
        if codec is not None:
            codec['types'].setdefault('???', 0)
    return models


def corpus_teams(proposal, split):
    raw = json.loads(Path(proposal['pool']['corpora'][split]['path']).read_text(encoding='utf-8'))
    return raw['teams']


def pool_with(work, purpose, ids, families):
    pool = dict(work['pool']); pool['selected'] = dict(pool['selected']) | {purpose:list(ids)}
    pool['teams'] = dict(pool['teams']) | {t:{'family_id':families[t],'split':'train' if purpose=='train' else 'development'} for t in ids}
    return work | {'pool':pool}


def opponents(cycle, n):
    # Deterministic interleaving of the fixed per-round mixture, repeated every round.
    order = [k for k,_ in sorted(((k,j) for k,c in cycle.items() for j in range(c)), key=lambda x: digest(['m3-opponent', *x]))]
    return [order[i % len(order)] for i in range(n)]


def balanced(rows):
    """Common mode/side law by row index for every arm and panel; the owner family's team follows the learner."""
    for i,r in enumerate(rows):
        owner, partner = r['teams'][r['learner_side']], r['teams'][1-r['learner_side']]
        side = (i//2) % 2
        r.update(mode=('cts','ots')[i % 2], learner_side=side, teams=[owner,partner] if side==0 else [partner,owner])
    return rows


def prepare(out):
    out = fresh_output(out); out.mkdir(parents=True)
    parent, accepted, proposal, corpora = assets(open_corpora=True)
    historical = list(proposal['pool']['selected']['train']); used_dev = set(proposal['pool']['selected']['development'])
    train_rows = corpus_teams(proposal, 'train'); dev_rows = corpus_teams(proposal, 'development')
    family = {t['semantic_team_id']:t['family_id'] for t in train_rows+dev_rows}
    held = {family[t] for t in historical}
    by_family = {}
    for t in train_rows:
        if t['family_id'] not in held:
            by_family.setdefault(t['family_id'], []).append(t['semantic_team_id'])
    extra = sorted(by_family, key=lambda f: digest(['m3-candidate-family', f]))[:DESIGN['candidate_families']-len(historical)]
    candidate = historical + [min(by_family[f], key=lambda t: digest(['m3-candidate-team', t])) for f in extra]
    used_dev_families = {family[t] for t in used_dev}
    dev_by_family = {}
    for t in dev_rows:
        if t['family_id'] not in used_dev_families:
            dev_by_family.setdefault(t['family_id'], []).append(t['semantic_team_id'])
    fresh = [min(dev_by_family[f], key=lambda t: digest(['m3-eval-team', t]))
             for f in sorted(dev_by_family, key=lambda f: digest(['m3-eval-family', f]))[:DESIGN['evaluation_families']]]
    assert len(set(candidate))==len(candidate)==DESIGN['candidate_families'] and len({family[t] for t in candidate})==len(candidate)
    assert len(fresh)==DESIGN['evaluation_families'] and not ({family[t] for t in fresh} & used_dev_families)
    seeds = parent['design']['training_seeds']; n = DESIGN['rounds']*DESIGN['games_per_round']
    rows = {}
    for seed in seeds:
        labels = opponents(DESIGN['opponent_cycle'], n)
        rows[str(seed)] = {}
        for arm, ids in (('control', historical), ('candidate', candidate)):
            generated = balanced(contexts(seed, f'm3-train-{arm}', ids, n))
            for i,(r,o) in enumerate(zip(generated, labels)):
                r.update(id=i % DESIGN['games_per_round'], opponent=o)
            rows[str(seed)][arm] = generated
        for phase, key in (('primary','evaluation_contexts_per_ancestry'),('secondary','secondary_contexts_per_ancestry')):
            ev = balanced(contexts(seed, f'm3-{phase}', fresh, DESIGN[key]))
            for i,r in enumerate(ev):
                r.update(id=i, opponent='heuristic' if phase=='primary' else 'variant')
            rows[str(seed)][phase] = ev
    write_json(out/'teams.json', {'historical':historical,'candidate':candidate,'evaluation':fresh,
                                  'families':{t:family[t] for t in set(candidate)|set(fresh)}})
    write_json(out/'rows.json', rows)
    plan = archive.manifest(PLAN)
    return seal(out, {'schema':'m3-broader-pool-basis-v1','design':DESIGN,'plan':binding(PLAN),'proposal':binding(PROPOSAL),
                      'sources':{n_:file_hash(ROOT/n_) for n_ in SOURCES},'final_family_games':0,
                      'scope':'training corpus families for training; fresh development families for evaluation'})


def load(basis):
    m = archive.manifest(basis/'run-manifest.json')
    assert m['design']==DESIGN, 'Milestone 3 design changed after freezing'
    teams = archive.strict_json(archive.checked(m['artifacts']['teams.json']))
    rows = archive.strict_json(archive.checked(m['artifacts']['rows.json']))
    return m, teams, rows


def arm_context(basis, arm):
    m, teams, rows = load(basis)
    parent, accepted, proposal, corpora = assets(open_corpora=True)
    plan = archive.manifest(PLAN); work = proposal | {'sources':plan['sources'],'source_digest':plan['source_digest']}
    ids = teams['historical'] if arm=='control' else teams['candidate']
    families = {t:proposal['pool']['teams'][t]['family_id'] if t in proposal['pool']['teams'] else teams['families'][t] for t in ids}
    work_arm = pool_with(work, 'train', ids, families)
    return m, teams, rows, parent, accepted, proposal, corpora, work_arm


def train(basis, seed, arm, out):
    out = fresh_output(out); out.mkdir(parents=True); started = time.perf_counter()
    m, teams, rows, parent, accepted, proposal, corpora, work_arm = arm_context(basis, arm)
    learner_cfg = parent['learner'] | {'epochs':DESIGN['epochs']}
    m_arm = parent | {'learner':learner_cfg, 'pool':work_arm['pool']}
    ct = tactical_learning.contract(m_arm, PROPOSAL, seed, 'typed-teacher-mixed')
    models, optimizer, steps = stage_models(parent, accepted, seed, 'final'); typeless(models)
    cursor = {'games':0,'steps':steps}; dex = archive.strict_json(archive.checked(proposal['dex']))
    from scripts.selfplay_train_loop import pikapro_corrections
    tactical_learning.audit_corrections = pikapro_corrections
    pool = pikapro_tactical_pool(work_arm, binding(PLAN), corpora, purpose='train')
    rounds = []
    try:
        all_rows = rows[str(seed)][arm]; g = DESIGN['games_per_round']
        for k in range(DESIGN['rounds']):
            r = tactical_learning.rollout(out/f'round-{k:03}', pool, models, optimizer, all_rows[k*g:(k+1)*g], m_arm, ct, cursor, float('inf'))
            cursor = r['cursor']
            rounds.append({x:r[x] for x in ('games','boundaries','samples','learning','timing','checkpoint','cursor')})
            print(f'{arm} {seed} round {k} samples={r["samples"]} steps={cursor["steps"]} {sum(r["timing"].values()):.1f}s', flush=True)
    finally:
        pool.close()
    write_json(out/'rounds.json', rounds)
    return seal(out, {'schema':'m3-arm-training-v1','basis':binding(basis/'run-manifest.json'),'ancestry':seed,'arm':arm,
                      'final_checkpoint':rounds[-1]['checkpoint'],'final_version':parameter_hash(models['learner']),
                      'contract_pool_sha256':digest(work_arm['pool']),'wall_seconds':time.perf_counter()-started,
                      'parent_version_steps':steps,'final_family_games':0})


def evaluate(basis, runs, out):
    out = fresh_output(out); out.mkdir(parents=True); started = time.perf_counter()
    m, teams, rows = load(basis)
    parent, accepted, proposal, corpora = assets(open_corpora=True)
    plan = archive.manifest(PLAN); work = proposal | {'sources':plan['sources'],'source_digest':plan['source_digest']}
    work_eval = pool_with(work, 'development', teams['evaluation'], teams['families'])
    dex = archive.strict_json(archive.checked(proposal['dex']))
    # Contracts record runtime flags that loading a stage changes; compute them first, as training did.
    arms = {}
    for arm in ('control','candidate'):
        _, _, _, _, _, _, _, work_arm = arm_context(basis, arm)
        m_arm = parent | {'learner':parent['learner'] | {'epochs':DESIGN['epochs']}, 'pool':work_arm['pool']}
        arms[arm] = (work_arm, m_arm, {seed:tactical_learning.contract(m_arm, PROPOSAL, seed, 'typed-teacher-mixed')
                                       for seed in parent['design']['training_seeds']})
    def policy(seed, arm):
        models, optimizer, steps = stage_models(parent, accepted, seed, 'final'); typeless(models)
        if arm=='parent':
            return models['learner']
        run = archive.manifest(runs/f'{arm}-{seed}'/'run-manifest.json')
        work_arm, m_arm, cts = arms[arm]
        # The saved contract's runtime fingerprint records process flags; every other field must match.
        ct = archive.manifest(archive.checked(run['final_checkpoint']))['contract']
        assert {k:v for k,v in ct.items() if k!='runtime'}=={k:v for k,v in cts[seed].items() if k!='runtime'}, 'Arm lineage changed'
        pool = pikapro_tactical_pool(work_arm, binding(PLAN), corpora, purpose='train')
        try:
            tactical_learning.restore(archive.checked(run['final_checkpoint']), models, optimizer, pool, ct, dex, config=m_arm['learner'])
        finally:
            pool.close()
        assert parameter_hash(models['learner'])==run['final_version']
        return models['learner']
    results = {}
    def play(phase):
        scores = {}
        for seed in parent['design']['training_seeds']:
            ev = rows[str(seed)][phase]
            for arm in ('parent','control','candidate'):
                model = policy(seed, arm); folder = out/phase/f'{arm}-{seed}'; folder.mkdir(parents=True)
                pool = TacticalPool(work_eval, binding(PLAN), corpora, purpose='development'); done = []
                try:
                    # Stored in bounded chunks, as the game writer requires.
                    for i in range(0, len(ev), 32):
                        chunk = folder/f'games-{i:04}'; chunk.mkdir()
                        batch, part, _ = collect(chunk, pool, {'learner':model}, ev[i:i+32], dex, float('inf'))
                        store_games(chunk, batch, part); done.extend(part)
                finally:
                    pool.close()
                scores[(seed, arm)] = [(g['rewards'][r['learner_side']]+1)/2 for r,g in zip(ev, done)]
                print(f'{phase} {seed} {arm} score={sum(scores[(seed,arm)])/len(ev):.4f}', flush=True)
        return scores
    def contrast(scores, phase, a, b):
        pairs = []
        for seed in parent['design']['training_seeds']:
            for r,x,y in zip(rows[str(seed)][phase], scores[(seed,a)], scores[(seed,b)]):
                pairs.append({'seed':seed,'families':[teams['families'][teams['evaluation'][k]] for k in r['teams']],
                              'learner_side':r['learner_side'],'context_id':r['context_id'],'value':x-y})
        iv = family_interval(pairs, seed=2026112501)
        return {k:iv[k] for k in ('mean','lower95','upper95','per_seed')} | {'pairs':len(pairs)}
    def absolute(scores, arm):
        vals = [v for (s,a),xs in scores.items() if a==arm for v in xs]
        return sum(vals)/len(vals)
    primary = play('primary')
    report = {'absolute':{a:absolute(primary, a) for a in ('parent','control','candidate')},
              'candidate_vs_control':contrast(primary,'primary','candidate','control'),
              'candidate_vs_parent':contrast(primary,'primary','candidate','parent'),
              'control_vs_parent':contrast(primary,'primary','control','parent')}
    g = DESIGN['primary']; c = report['candidate_vs_control']; per = list(c['per_seed'].values())
    screens = {'gain':c['mean']>=g['gain'],'lower95':c['lower95']>g['lower95'],'positive_ancestries':sum(x>0 for x in per)>=g['positive_ancestries'],
               'ancestry_floor':min(per)>=g['ancestry_floor'],'over_parent':report['candidate_vs_parent']['mean']>g['over_parent']}
    report['primary_screens'] = screens; report['primary_pass'] = all(screens.values())
    if report['primary_pass']:
        secondary = play('secondary'); s = contrast(secondary,'secondary','candidate','control'); sg = DESIGN['secondary']; sp = list(s['per_seed'].values())
        report['secondary'] = s | {'screens':{'gain':s['mean']>=sg['gain'],'lower95':s['lower95']>sg['lower95'],
                                              'positive_ancestries':sum(x>0 for x in sp)>=sg['positive_ancestries'],'ancestry_floor':min(sp)>=sg['ancestry_floor']}}
        report['secondary']['pass'] = all(report['secondary']['screens'].values())
    report['decision'] = 'advance' if report.get('secondary',{}).get('pass') else 'stop'
    report['wall_seconds'] = time.perf_counter()-started
    write_json(out/'report.json', report)
    return seal(out, {'schema':'m3-broader-pool-evaluation-v1','basis':binding(basis/'run-manifest.json'),'decision':report['decision'],
                      'final_family_games':0})


def main():
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest='action', required=True)
    c = sub.add_parser('prepare'); c.add_argument('--out', required=True, type=Path)
    c = sub.add_parser('train'); c.add_argument('--basis', required=True, type=Path); c.add_argument('--ancestry', required=True, type=int)
    c.add_argument('--arm', required=True, choices=('control','candidate')); c.add_argument('--out', required=True, type=Path)
    c = sub.add_parser('evaluate'); c.add_argument('--basis', required=True, type=Path); c.add_argument('--runs', required=True, type=Path)
    c.add_argument('--out', required=True, type=Path)
    a = p.parse_args()
    if a.action=='prepare':
        print(prepare(a.out))
    elif a.action=='train':
        print(train(a.basis.resolve(), a.ancestry, a.arm, a.out))
    else:
        print(evaluate(a.basis.resolve(), a.runs.resolve(), a.out))


if __name__=='__main__':
    main()
