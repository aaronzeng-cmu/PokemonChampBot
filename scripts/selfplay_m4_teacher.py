"""Milestone 4 single policy change: original-heuristic teacher warm start, then unchanged PPO
(prepare -> warm x3 -> train x3 -> evaluate)

The phase-swap localization found a policy-wide gap: handing every P3BS decision to the original heuristic on the
same view gained about 13 points, with no single phase qualifying. The change keeps P3BS's own warm-start recipe
(separate teacher optimizer, 512 steps of 64, PPO moments untouched) and replaces only the teacher with the original
heuristic's choice on P3BS-visited training states. PPO afterwards is milestone 3's control schedule exactly, so the
milestone 3 control finals are the matched control.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.doubles.selfplay import archival_contract as archive, tactical_learning  # noqa: E402
from src.doubles.selfplay.batched_pilot import optimizer_for  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output, seal  # noqa: E402
from src.doubles.selfplay.competence_assets import PROPOSAL, stage_models  # noqa: E402
from src.doubles.selfplay.defensive_pilot import collect, store_games  # noqa: E402
from src.doubles.selfplay.diverse_coordinates import canonical  # noqa: E402
from src.doubles.selfplay.diverse_design import contexts  # noqa: E402
from src.doubles.selfplay.diverse_opponents import JointHeuristic  # noqa: E402
from src.doubles.selfplay.pikapro_env import pikapro_tactical_pool  # noqa: E402
from src.doubles.selfplay.preview_study import assets  # noqa: E402
from src.doubles.selfplay.protect_branches import family_interval  # noqa: E402
from src.doubles.selfplay.provenance import digest, file_hash, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402
from src.doubles.selfplay.smoke_model import from_json, parameter_hash  # noqa: E402
from src.doubles.selfplay.smoke_ppo import state_hash  # noqa: E402
from src.doubles.selfplay.tactical_features import encode  # noqa: E402
from src.doubles.selfplay.tactical_protocol import TacticalPool  # noqa: E402
from src.doubles.selfplay.tactical_supervision import TeacherSample, episode_partition, warm_start  # noqa: E402
import scripts.selfplay_m3_pools as M3  # noqa: E402
import scripts.selfplay_m4_critic as C  # noqa: E402

M3_BASIS = ROOT/'tmp/selfplay-m3-pools-01/basis'; M3_RUNS = ROOT/'tmp/selfplay-m3-pools-01/runs'
STATES = ROOT/'tmp/selfplay-m4-critic-01'
DESIGN = {'schema':'m4-heuristic-teacher-design-v1',
          'teacher':{'policy':'original heuristic (actor-joint-heuristic-v1), one-hot on its choice from the actor view',
                     'states':'P3BS-final learner decisions in the critic comparison training games (128 training families)',
                     'samples':4096,'steps':512,'batch':64,'microbatch':8,'validation_modulus':5,'seed':2026112551,
                     'optimizer':'separate AdamW with the learner configuration; PPO moments untouched'},
          'ppo':'milestone 3 control schedule (24 rounds x 64 games, 2 epochs, historical 32 teams, same opponent law)',
          'control':'milestone 3 control finals (P3BS final + the same PPO, no teacher change)',
          'evaluation_families':32,'primary_contexts':192,'secondary_contexts':64,'arms':['parent','control','warm','candidate'],
          'primary':{'contrast':'candidate - control vs original heuristic','gain':.05,'lower95':0.,'positive_ancestries':2,
                     'ancestry_floor':-.05,'over_parent':0.},
          'secondary':{'opponent':'variant','contrast':'candidate - control','gain':.02,'lower95':-.05,'positive_ancestries':2,
                       'ancestry_floor':-.05},
          'advance':'primary and secondary both pass','engine':{'training':'pikapro-0.2.0','evaluation':'pinned reference'},
          'final_family_games':0,'budget_minutes':120}
SOURCES = ['scripts/selfplay_m4_teacher.py','scripts/selfplay_m3_pools.py','scripts/selfplay_m4_critic.py',
           'src/doubles/selfplay/pikapro_env.py','scripts/pikapro_view_bridge.js']


def prepare(out):
    out = fresh_output(out); out.mkdir(parents=True)
    parent, accepted, proposal, corpora = assets(open_corpora=True)
    m3 = archive.manifest(M3_BASIS/'run-manifest.json'); t3 = archive.strict_json(archive.checked(m3['artifacts']['teams.json']))
    dev = M3.corpus_teams(proposal, 'development'); family = {t['semantic_team_id']:t['family_id'] for t in dev}
    used = {family[t] for t in proposal['pool']['selected']['development']} | {family[t] for t in t3['evaluation']}
    by_family = {}
    for t in dev:
        if t['family_id'] not in used:
            by_family.setdefault(t['family_id'], []).append(t['semantic_team_id'])
    fresh = [min(by_family[f], key=lambda t: digest(['m4-teacher-eval-team', t]))
             for f in sorted(by_family, key=lambda f: digest(['m4-teacher-eval-family', f]))[:DESIGN['evaluation_families']]]
    require(len({family[t] for t in fresh}) == len(fresh) == DESIGN['evaluation_families'], 'Fresh development families required')
    rows = {}
    for seed in parent['design']['training_seeds']:
        rows[str(seed)] = {}
        for phase, n, opp in (('primary', DESIGN['primary_contexts'], 'heuristic'), ('secondary', DESIGN['secondary_contexts'], 'variant')):
            ev = M3.balanced(contexts(seed, f'm4-teacher-{phase}', fresh, n))
            for i, r in enumerate(ev):
                r.update(id=i, opponent=opp)
            rows[str(seed)][phase] = ev
    write_json(out/'teams.json', {'evaluation':fresh,'families':{t:family[t] for t in fresh}})
    write_json(out/'rows.json', rows)
    return seal(out, {'schema':'m4-heuristic-teacher-basis-v1','design':DESIGN,'m3_basis':binding(M3_BASIS/'run-manifest.json'),
                      'states':binding(STATES/'basis'/'run-manifest.json'),'sources':{n:file_hash(ROOT/n) for n in SOURCES},
                      'final_family_games':0,'unused_development_families_after':len(by_family)-len(fresh)})


def load(basis):
    m = archive.manifest(basis/'run-manifest.json'); require(m['design'] == DESIGN, 'Teacher design changed after freezing')
    return m, archive.strict_json(archive.checked(m['artifacts']['teams.json'])), archive.strict_json(archive.checked(m['artifacts']['rows.json']))


def teacher_samples(seed, model, dex):
    """Original-heuristic one-hot labels on P3BS-visited training states; episode split, no state leakage."""
    _, teams, rows = C.load(STATES/'basis'); rows = rows[str(seed)]
    gm = archive.manifest(STATES/'games'/f'ancestry-{seed}'/'run-manifest.json'); raw, episodes = [], []
    for i in range(0, len(rows), 64):
        for r in rows[i:i+64]:
            g = C.read_game(STATES/'games'/f'ancestry-{seed}'/f'games-{i:04}'/'games'/f'game-{r["id"]}.json.gz')
            for s in [r['learner_side']] + ([1-r['learner_side']] if r['opponent'] == 'current' else []):
                for t in g['trajectories'][s]:
                    require(t['policy_version'] == gm['version'], 'Teacher state from another policy')
                    raw.append(t['actor']); episodes.append((r['context_id'], s, t['boundary']))
    order = sorted(range(len(raw)), key=lambda k: digest(['m4-teacher-state', seed, *episodes[k]]))
    heuristic = JointHeuristic(dex); out, seen = [], {}
    t = DESIGN['teacher']
    for k in order:
        actor = from_json(raw[k]); chart = canonical(actor)
        h = heuristic.decision(actor).candidate
        n = len(chart.actor.preview_orders if chart.actor.phase == 'preview' else chart.actor.pairs)
        q = [0.]*n; q[chart.to_canonical[h]] = 1.
        context = episodes[k][0]; part = episode_partition(context, t['seed'], t['validation_modulus'])
        key = digest(chart.actor.as_json())
        if seen.setdefault(key, part) != part:
            continue
        out.append(TeacherSample(encode(chart.actor, model.config), tuple(q), context, part, key))
        if len(out) >= t['samples']:
            break
    return out


def warm(basis, seed, out):
    out = fresh_output(out); out.mkdir(parents=True); started = time.perf_counter()
    load(basis); parent, accepted, proposal, corpora = assets(open_corpora=True)
    dex = archive.strict_json(archive.checked(proposal['dex']))
    models, optimizer, steps = stage_models(parent, accepted, seed, 'final'); M3.typeless(models)
    require(models['current'] is models['learner'], 'Self-play role must share the learner')
    samples = teacher_samples(seed, models['learner'], dex); t = DESIGN['teacher']
    before = state_hash(optimizer.state_dict()); version = parameter_hash(models['learner'])
    supervised = optimizer_for(models['learner'], parent['learner'])
    metrics = warm_start(models['learner'], supervised, samples, {'teacher_steps':t['steps'],'teacher_batch':t['batch'],
                         'teacher_microbatch':t['microbatch'],'teacher_seed':t['seed']})
    require(state_hash(optimizer.state_dict()) == before, 'Teacher loss changed inherited PPO moments')
    import torch
    torch.save(models['learner'].state_dict(), out/'learner.pt')
    write_json(out/'metrics.json', {k:v for k, v in metrics.items() if k != 'steps'} |
               {'step_cross_entropy':[s['cross_entropy'] for s in metrics['steps']],'samples':len(samples),
                'validation_samples':sum(s.partition == 'validation' for s in samples)})
    return seal(out, {'schema':'m4-heuristic-teacher-warm-v1','basis':binding(basis/'run-manifest.json'),'ancestry':seed,
                      'parent_version':version,'warm_version':parameter_hash(models['learner']),'ppo_optimizer':before,
                      'ppo_steps':steps,'seconds':time.perf_counter()-started,'final_family_games':0})


def warmed(seed, warm_dir, parent, accepted):
    import torch
    models, optimizer, steps = stage_models(parent, accepted, seed, 'final'); M3.typeless(models)
    w = archive.manifest(warm_dir/'run-manifest.json')
    models['learner'].load_state_dict(torch.load(archive.checked(w['artifacts']['learner.pt']), weights_only=True))
    require(parameter_hash(models['learner']) == w['warm_version'] and models['current'] is models['learner'], 'Warm state drift')
    return models, optimizer, steps, w


def candidate_context(seed, warm_dir):
    m, teams, rows, parent, accepted, proposal, corpora, work_arm = M3.arm_context(M3_BASIS, 'control')
    m_arm = parent | {'learner':parent['learner'] | {'epochs':M3.DESIGN['epochs']}, 'pool':work_arm['pool']}
    ct = tactical_learning.contract(m_arm, PROPOSAL, seed, 'typed-teacher-mixed', warm=binding(warm_dir/'run-manifest.json'))
    return m, rows, parent, accepted, proposal, corpora, work_arm, m_arm, ct


def train(basis, seed, warm_dir, out):
    out = fresh_output(out); out.mkdir(parents=True); started = time.perf_counter(); load(basis)
    m, rows, parent, accepted, proposal, corpora, work_arm, m_arm, ct = candidate_context(seed, warm_dir)
    models, optimizer, steps, w = warmed(seed, warm_dir, parent, accepted)
    from scripts.selfplay_train_loop import pikapro_corrections
    tactical_learning.audit_corrections = pikapro_corrections
    pool = pikapro_tactical_pool(work_arm, binding(M3.PLAN), corpora, purpose='train'); cursor = {'games':0,'steps':steps}; rounds = []
    try:
        all_rows = rows[str(seed)]['control']; g = M3.DESIGN['games_per_round']
        for k in range(M3.DESIGN['rounds']):
            r = tactical_learning.rollout(out/f'round-{k:03}', pool, models, optimizer, all_rows[k*g:(k+1)*g], m_arm, ct, cursor, float('inf'))
            cursor = r['cursor']; rounds.append({x:r[x] for x in ('games','boundaries','samples','learning','timing','checkpoint','cursor')})
            print(f'candidate {seed} round {k} steps={cursor["steps"]} {sum(r["timing"].values()):.1f}s', flush=True)
    finally:
        pool.close()
    write_json(out/'rounds.json', rounds)
    return seal(out, {'schema':'m4-heuristic-teacher-training-v1','basis':binding(basis/'run-manifest.json'),'ancestry':seed,
                      'warm':binding(warm_dir/'run-manifest.json'),'final_checkpoint':rounds[-1]['checkpoint'],
                      'final_version':parameter_hash(models['learner']),'wall_seconds':time.perf_counter()-started,'final_family_games':0})


def evaluate(basis, warms, runs, out):
    out = fresh_output(out); out.mkdir(parents=True); started = time.perf_counter()
    m, teams, rows = load(basis); parent, accepted, proposal, corpora = assets(open_corpora=True)
    plan = archive.manifest(M3.PLAN); work = proposal | {'sources':plan['sources'],'source_digest':plan['source_digest']}
    work_eval = M3.pool_with(work, 'development', teams['evaluation'], teams['families'])
    dex = archive.strict_json(archive.checked(proposal['dex'])); seeds = parent['design']['training_seeds']
    # Contracts first: loading a stage flips process flags that the runtime fingerprint records.
    contracts = {}
    for seed in seeds:
        _, _, _, _, _, _, _, m_arm, ct = candidate_context(seed, warms/f'ancestry-{seed}')
        _, _, _, _, _, _, _, work_c = M3.arm_context(M3_BASIS, 'control')
        contracts[seed] = (m_arm, ct, tactical_learning.contract(m_arm, PROPOSAL, seed, 'typed-teacher-mixed'), work_c)
    def strip(c):
        return {k:v for k, v in c.items() if k != 'runtime'}
    def policy(seed, arm):
        m_arm, ct_cand, ct_ctrl, work_c = contracts[seed]
        if arm in ('warm', 'candidate'):
            models, optimizer, steps, w = warmed(seed, warms/f'ancestry-{seed}', parent, accepted)
        else:
            models, optimizer, steps = stage_models(parent, accepted, seed, 'final'); M3.typeless(models)
        if arm in ('parent', 'warm'):
            return models['learner']
        run = archive.manifest((runs/f'ancestry-{seed}' if arm == 'candidate' else M3_RUNS/f'control-{seed}')/'run-manifest.json')
        saved = archive.manifest(archive.checked(run['final_checkpoint']))['contract']
        require(strip(saved) == strip(ct_cand if arm == 'candidate' else ct_ctrl), 'Arm lineage changed')
        pool = M3.pikapro_tactical_pool(work_c, binding(M3.PLAN), corpora, purpose='train')
        try:
            tactical_learning.restore(archive.checked(run['final_checkpoint']), models, optimizer, pool, saved, dex, config=m_arm['learner'])
        finally:
            pool.close()
        require(parameter_hash(models['learner']) == run['final_version'], 'Final version mismatch')
        return models['learner']
    def play(phase):
        scores = {}
        for seed in seeds:
            ev = rows[str(seed)][phase]
            for arm in DESIGN['arms']:
                model = policy(seed, arm); folder = out/phase/f'{arm}-{seed}'; folder.mkdir(parents=True); done = []
                pool = TacticalPool(work_eval, binding(M3.PLAN), corpora, purpose='development')
                try:
                    for i in range(0, len(ev), 32):
                        chunk = folder/f'games-{i:04}'; chunk.mkdir()
                        batch, part, _ = collect(chunk, pool, {'learner':model}, ev[i:i+32], dex, float('inf'))
                        store_games(chunk, batch, part); done.extend(part)
                finally:
                    pool.close()
                scores[(seed, arm)] = [(g['rewards'][r['learner_side']]+1)/2 for r, g in zip(ev, done)]
                print(f'{phase} {seed} {arm} score={np.mean(scores[(seed, arm)]):.4f}', flush=True)
        return scores
    def contrast(scores, phase, a, b):
        pairs = [{'seed':seed,'families':[teams['families'][teams['evaluation'][k]] for k in r['teams']],
                  'learner_side':r['learner_side'],'context_id':r['context_id'],'value':x-y}
                 for seed in seeds for r, x, y in zip(rows[str(seed)][phase], scores[(seed, a)], scores[(seed, b)])]
        iv = family_interval(pairs, seed=2026112552)
        return {k:iv[k] for k in ('mean','lower95','upper95','per_seed')} | {'pairs':len(pairs)}
    def screens(c, g, over=None):
        per = list(c['per_seed'].values())
        s = {'gain':c['mean'] >= g['gain'],'lower95':c['lower95'] > g['lower95'],
             'positive_ancestries':sum(x > 0 for x in per) >= g['positive_ancestries'],'ancestry_floor':min(per) >= g['ancestry_floor']}
        if over is not None:
            s['over_parent'] = over['mean'] > g['over_parent']
        return s
    report = {}
    for phase, g in (('primary', DESIGN['primary']), ('secondary', DESIGN['secondary'])):
        sc = play(phase)
        r = {'absolute':{a:float(np.mean([v for (s, x), vs in sc.items() if x == a for v in vs])) for a in DESIGN['arms']},
             'candidate_vs_control':contrast(sc, phase, 'candidate', 'control'),'candidate_vs_parent':contrast(sc, phase, 'candidate', 'parent'),
             'warm_vs_parent':contrast(sc, phase, 'warm', 'parent'),'control_vs_parent':contrast(sc, phase, 'control', 'parent')}
        r['screens'] = screens(r['candidate_vs_control'], g, r['candidate_vs_parent'] if phase == 'primary' else None)
        r['pass'] = all(r['screens'].values()); report[phase] = r
    report['decision'] = 'advance' if report['primary']['pass'] and report['secondary']['pass'] else 'stop'
    report['wall_seconds'] = time.perf_counter()-started
    write_json(out/'report.json', report)
    return seal(out, {'schema':'m4-heuristic-teacher-evaluation-v1','basis':binding(basis/'run-manifest.json'),'decision':report['decision'],
                      'final_family_games':0})


def main():
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest='action', required=True)
    c = sub.add_parser('prepare'); c.add_argument('--out', required=True, type=Path)
    c = sub.add_parser('warm'); c.add_argument('--basis', required=True, type=Path); c.add_argument('--ancestry', required=True, type=int); c.add_argument('--out', required=True, type=Path)
    c = sub.add_parser('train'); c.add_argument('--basis', required=True, type=Path); c.add_argument('--ancestry', required=True, type=int)
    c.add_argument('--warm', required=True, type=Path); c.add_argument('--out', required=True, type=Path)
    c = sub.add_parser('evaluate'); c.add_argument('--basis', required=True, type=Path); c.add_argument('--warms', required=True, type=Path)
    c.add_argument('--runs', required=True, type=Path); c.add_argument('--out', required=True, type=Path)
    a = p.parse_args()
    if a.action == 'prepare':
        print(prepare(a.out))
    elif a.action == 'warm':
        print(warm(a.basis.resolve(), a.ancestry, a.out))
    elif a.action == 'train':
        print(train(a.basis.resolve(), a.ancestry, a.warm.resolve(), a.out))
    else:
        print(evaluate(a.basis.resolve(), a.warms.resolve(), a.runs.resolve(), a.out))


if __name__ == '__main__':
    main()
