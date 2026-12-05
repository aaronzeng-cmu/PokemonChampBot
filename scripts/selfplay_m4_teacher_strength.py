"""Milestone 4 teacher development, diagnostic: does a stronger imitation phase raise absolute strength?
(prepare -> warm x3 -> train x3 -> evaluate)

Compared on the value diagnostic's 96 training families (already used for diagnostics only; no development,
final or untouched training family), against the original heuristic and the conservative variant, on Pikapro:
  parent         P3BS final
  teacher-512    the replicated recipe's finals (tmp/selfplay-m4-teacher-01/runs: 4,096 states, 512 steps, 24 PPO rounds)
  strong-warm    original-heuristic warm start on 16,384 P3BS-visited states, 2,048 steps (no PPO)
  strong         strong-warm + the same 24 PPO rounds (milestone 3 control schedule)
Diagnostic only: it ranks the candidate change for the next development test; it promotes nothing.
"""
import argparse
from dataclasses import replace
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
from src.doubles.selfplay.diverse_design import contexts  # noqa: E402
from src.doubles.selfplay.pikapro_env import pikapro_tactical_pool  # noqa: E402
from src.doubles.selfplay.preview_study import assets  # noqa: E402
from src.doubles.selfplay.protect_branches import family_interval  # noqa: E402
from src.doubles.selfplay.provenance import file_hash, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402
from src.doubles.selfplay.smoke_model import parameter_hash  # noqa: E402
from src.doubles.selfplay.smoke_ppo import state_hash  # noqa: E402
from src.doubles.selfplay.tactical_learning import TacticalCollector  # noqa: E402
from src.doubles.selfplay.tactical_supervision import warm_start  # noqa: E402
import scripts.selfplay_m3_pools as M3  # noqa: E402
import scripts.selfplay_m4_teacher as T  # noqa: E402
import scripts.selfplay_m4_value as V  # noqa: E402

ARMS = ('parent', 'teacher-512', 'strong-warm', 'strong')
DESIGN = {'schema':'m4-teacher-strength-diagnostic-v1','arms':list(ARMS),
          'strong':T.DESIGN['teacher'] | {'samples':16384,'steps':2048},
          'ppo':'milestone 3 control schedule (24 rounds), as the replicated recipe',
          'families':'value diagnostic 96 training families (diagnostic use only)','contexts':384,'opponents':['heuristic','variant'],
          'engine':'pikapro-0.2.0','decision':'diagnostic ranking only','final_family_games':0}
SOURCES = ['scripts/selfplay_m4_teacher_strength.py','scripts/selfplay_m4_teacher.py']


def prepare(out):
    out = fresh_output(out); out.mkdir(parents=True)
    parent, _, _, _ = assets(open_corpora=True); _, vt, _ = V.load(V.ROOT/'tmp/selfplay-m4-value-01/basis')
    rows = {}
    for s in parent['design']['training_seeds']:
        rows[str(s)] = {o:[r | {'opponent':o, 'id':i} for i, r in enumerate(contexts(s, f'm4-strength-{o}', vt['ids'], DESIGN['contexts']))]
                        for o in DESIGN['opponents']}
    write_json(out/'teams.json', {'ids':vt['ids'],'families':vt['families']}); write_json(out/'rows.json', rows)
    return seal(out, {'schema':'m4-teacher-strength-basis-v1','design':DESIGN,'sources':{n:file_hash(ROOT/n) for n in SOURCES},'final_family_games':0})


def load(basis):
    m = archive.manifest(basis/'run-manifest.json'); require(m['design'] == DESIGN, 'Strength design changed')
    return m, archive.strict_json(archive.checked(m['artifacts']['teams.json'])), archive.strict_json(archive.checked(m['artifacts']['rows.json']))


def warm(basis, seed, out):
    """T.warm with the strong sample and step counts (same states pool, labels, split, optimizer)."""
    out = fresh_output(out); out.mkdir(parents=True); started = time.perf_counter(); load(basis)
    parent, accepted, proposal, corpora = assets(open_corpora=True); dex = archive.strict_json(archive.checked(proposal['dex']))
    models, optimizer, steps = stage_models(parent, accepted, seed, 'final'); M3.typeless(models)
    saved = T.DESIGN['teacher']; T.DESIGN['teacher'] = DESIGN['strong']
    try:
        samples = T.teacher_samples(seed, models['learner'], dex)
    finally:
        T.DESIGN['teacher'] = saved
    t = DESIGN['strong']; before = state_hash(optimizer.state_dict()); version = parameter_hash(models['learner'])
    supervised = optimizer_for(models['learner'], parent['learner'])
    metrics = warm_start(models['learner'], supervised, samples, {'teacher_steps':t['steps'],'teacher_batch':t['batch'],
                         'teacher_microbatch':t['microbatch'],'teacher_seed':t['seed']})
    require(state_hash(optimizer.state_dict()) == before, 'Teacher loss changed inherited PPO moments')
    import torch
    torch.save(models['learner'].state_dict(), out/'learner.pt')
    write_json(out/'metrics.json', {k:v for k, v in metrics.items() if k != 'steps'} | {'samples':len(samples),
               'validation_samples':sum(s.partition == 'validation' for s in samples)})
    return seal(out, {'schema':'m4-heuristic-teacher-warm-v1','basis':binding(basis/'run-manifest.json'),'ancestry':seed,
                      'parent_version':version,'warm_version':parameter_hash(models['learner']),'ppo_optimizer':before,
                      'ppo_steps':steps,'seconds':time.perf_counter()-started,'final_family_games':0,'strength':'strong'})


def typeless_opponents(population):
    """Showdown's typeless '???' type (after Burn Up and the like) takes neutral damage. The sealed scripted opponents'
    type tables have no entry for it and raise KeyError; give it an empty (all-neutral) entry, as typeless() does for
    the model codec. Every previously handled state is unchanged."""
    for special in getattr(population, 'special', {}).values():
        if isinstance(getattr(special, 'types', None), dict):
            special.types.setdefault('???', {})


def policy(seed, arm, root, parent, accepted, corpora, dex):
    if arm == 'parent':
        models, _, _ = stage_models(parent, accepted, seed, 'final'); M3.typeless(models); return models['learner']
    warm_dir = (ROOT/'tmp/selfplay-m4-teacher-01/warm' if arm == 'teacher-512' else root/'warm')/f'ancestry-{seed}'
    models, optimizer, steps, w = T.warmed(seed, warm_dir, parent, accepted)
    if arm == 'strong-warm':
        return models['learner']
    run_dir = (ROOT/'tmp/selfplay-m4-teacher-01/runs' if arm == 'teacher-512' else root/'runs')/f'ancestry-{seed}'
    run = archive.manifest(run_dir/'run-manifest.json'); saved = archive.manifest(archive.checked(run['final_checkpoint']))['contract']
    _, _, _, _, _, _, work_arm, m_arm, _ = T.candidate_context(seed, warm_dir)
    pool = pikapro_tactical_pool(work_arm, binding(M3.PLAN), corpora, purpose='train')
    try:
        tactical_learning.restore(archive.checked(run['final_checkpoint']), models, optimizer, pool, saved, dex, config=m_arm['learner'])
    finally:
        pool.close()
    require(parameter_hash(models['learner']) == run['final_version'], f'{arm} final drift')
    return models['learner']


def evaluate(basis, root, seed, out):
    out = fresh_output(out); out.mkdir(parents=True); started = time.perf_counter()
    _, teams, rows = load(basis); rows = rows[str(seed)]
    parent, accepted, proposal, corpora = assets(open_corpora=True); dex = archive.strict_json(archive.checked(proposal['dex']))
    plan = archive.manifest(M3.PLAN); work = proposal | {'sources':plan['sources'],'source_digest':plan['source_digest']}
    pols = {a:policy(seed, a, root, parent, accepted, corpora, dex) for a in ARMS}
    pool = pikapro_tactical_pool(M3.pool_with(work, 'train', teams['ids'], teams['families']), binding(M3.PLAN), corpora, purpose='train')
    scores = {}
    try:
        for arm in ARMS:
            for opp in DESIGN['opponents']:
                ev = rows[opp]; got = []
                for i in range(0, len(ev), 64):
                    part = ev[i:i+64]; batch = TacticalCollector(pool, pool.ids, {'learner':pols[arm]}, part, dex=dex)
                    typeless_opponents(batch.policy); games = batch.finish(float('inf'))
                    got += [(g['rewards'][r['learner_side']]+1)/2 for r, g in zip(part, games, strict=True)]
                scores[f'{arm}|{opp}'] = got; print(f'{seed} {arm} vs {opp} score={np.mean(got):.4f}', flush=True)
    finally:
        pool.close()
    write_json(out/'scores.json', scores)
    return seal(out, {'schema':'m4-teacher-strength-play-v1','basis':binding(basis/'run-manifest.json'),'seed':seed,
                      'seconds':time.perf_counter()-started,'final_family_games':0})


def analyze(basis, root, out):
    out = fresh_output(out); out.mkdir(parents=True); _, teams, rows = load(basis); sc = {}
    for s in sorted(rows):
        m = archive.manifest(root/'evaluation'/f'ancestry-{s}'/'run-manifest.json'); sc[s] = archive.strict_json(archive.checked(m['artifacts']['scores.json']))
    report = {'absolute':{k:float(np.mean([x for s in sc for x in sc[s][k]])) for k in sc[next(iter(sc))]}}
    for opp in DESIGN['opponents']:
        for a, b in (('strong', 'teacher-512'), ('strong', 'parent'), ('strong-warm', 'teacher-512'), ('teacher-512', 'parent')):
            units = [{'seed':int(s),'families':[teams['families'][teams['ids'][k]] for k in r['teams']],'learner_side':r['learner_side'],
                      'context_id':r['context_id'],'value':x-y} for s in sc for r, x, y in zip(rows[s][opp], sc[s][f'{a}|{opp}'], sc[s][f'{b}|{opp}'])]
            iv = family_interval(units, seed=2026112601); report[f'{a}_minus_{b}|{opp}'] = {k:iv[k] for k in ('mean','lower95','upper95','per_seed')}
    write_json(out/'report.json', report)
    return seal(out, {'schema':'m4-teacher-strength-report-v1','basis':binding(basis/'run-manifest.json'),'final_family_games':0})


def main():
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest='action', required=True)
    c = sub.add_parser('prepare'); c.add_argument('--out', required=True, type=Path)
    c = sub.add_parser('warm'); c.add_argument('--basis', required=True, type=Path); c.add_argument('--ancestry', required=True, type=int); c.add_argument('--out', required=True, type=Path)
    c = sub.add_parser('train'); c.add_argument('--basis', required=True, type=Path); c.add_argument('--ancestry', required=True, type=int)
    c.add_argument('--warm', required=True, type=Path); c.add_argument('--out', required=True, type=Path)
    c = sub.add_parser('evaluate'); c.add_argument('--basis', required=True, type=Path); c.add_argument('--root', required=True, type=Path)
    c.add_argument('--ancestry', required=True, type=int); c.add_argument('--out', required=True, type=Path)
    c = sub.add_parser('analyze'); c.add_argument('--basis', required=True, type=Path); c.add_argument('--root', required=True, type=Path); c.add_argument('--out', required=True, type=Path)
    a = p.parse_args()
    if a.action == 'prepare':
        print(prepare(a.out))
    elif a.action == 'warm':
        print(warm(a.basis.resolve(), a.ancestry, a.out))
    elif a.action == 'train':
        # The replicated recipe's PPO stage, unchanged, from the strong warm start.
        T.load = lambda basis: None
        print(T.train(a.basis.resolve(), a.ancestry, a.warm.resolve(), a.out))
    elif a.action == 'evaluate':
        print(evaluate(a.basis.resolve(), a.root.resolve(), a.ancestry, a.out))
    else:
        print(analyze(a.basis.resolve(), a.root.resolve(), a.out))


if __name__ == '__main__':
    main()
