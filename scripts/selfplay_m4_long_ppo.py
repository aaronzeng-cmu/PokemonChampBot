"""Milestone 4 teacher development, diagnostic: does much longer PPO after the teacher warm start add strength?
(prepare -> train x3 -> evaluate x3 -> analyze)

Continues each original ancestry's teacher-512 final (tmp/selfplay-m4-teacher-01/runs, 24 PPO rounds) for 72 more
rounds of the milestone 3 control law (64 games, 2 epochs, historical 32 teams, opponent cycle 40 self / 12 heuristic /
4 x prior-0..2), on fresh rows. Evaluates the parent and the 24-, 48- and 96-round checkpoints against the original
heuristic and the conservative variant on the value diagnostic's 96 spent training families (Pikapro).
The reserved 64-family development panel (config/selfplay/m4_development_panel_01.json) is not used and is checked
disjoint. Diagnostic only: it ranks the next candidate change; it promotes nothing.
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
from src.doubles.selfplay.campaign_preparation import binding, fresh_output, seal  # noqa: E402
from src.doubles.selfplay.competence_assets import stage_models  # noqa: E402
from src.doubles.selfplay.diverse_design import contexts  # noqa: E402
from src.doubles.selfplay.pikapro_env import pikapro_tactical_pool  # noqa: E402
from src.doubles.selfplay.preview_study import assets  # noqa: E402
from src.doubles.selfplay.protect_branches import family_interval  # noqa: E402
from src.doubles.selfplay.provenance import file_hash, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402
from src.doubles.selfplay.smoke_model import parameter_hash  # noqa: E402
from src.doubles.selfplay.tactical_learning import TacticalCollector  # noqa: E402
import scripts.selfplay_m3_pools as M3  # noqa: E402
import scripts.selfplay_m4_teacher as T  # noqa: E402
import scripts.selfplay_m4_value as V  # noqa: E402
from scripts.selfplay_m4_teacher_strength import typeless_opponents  # noqa: E402

TEACHER = ROOT/'tmp/selfplay-m4-teacher-01'; RESERVED = ROOT/'config/selfplay/m4_development_panel_01.json'
ARMS = ('parent', 'round-24', 'round-48', 'round-96')
DESIGN = {'schema':'m4-long-ppo-diagnostic-v1','extra_rounds':72,'checkpoints':[24, 48, 96],'arms':list(ARMS),
          'ppo':'milestone 3 control law on fresh rows (phase m4-long-ppo)','families':'value diagnostic 96 spent training families',
          'contexts':384,'opponents':['heuristic','variant'],'engine':'pikapro-0.2.0','decision':'diagnostic ranking only',
          'reserved_panel':'config/selfplay/m4_development_panel_01.json (unused, checked disjoint)','final_family_games':0}
SOURCES = ['scripts/selfplay_m4_long_ppo.py','scripts/selfplay_m4_teacher.py','scripts/selfplay_m4_teacher_strength.py']


def reserved():
    d = json.loads(RESERVED.read_text(encoding='utf-8'))
    return {a for r in d['panel'] for a in r['family_aliases']}, {t for r in d['panel'] for t in r['all_team_ids']}


def prepare(out):
    out = fresh_output(out); out.mkdir(parents=True)
    parent, _, _, _ = assets(open_corpora=True); _, vt, _ = V.load(V.ROOT/'tmp/selfplay-m4-value-01/basis')
    t3 = archive.strict_json(archive.checked(archive.manifest(M3.ROOT/'tmp/selfplay-m3-pools-01/basis/run-manifest.json')['artifacts']['teams.json']))
    fams, teams = reserved()
    require(not (fams & set(vt['families'].values())) and not (teams & (set(vt['ids']) | set(t3['historical']))), 'Reserved panel overlap')
    rows = {}
    for s in parent['design']['training_seeds']:
        n = 64*DESIGN['extra_rounds']; ppo = M3.balanced(contexts(s, 'm4-long-ppo', list(t3['historical']), n))
        for i, (r, o) in enumerate(zip(ppo, M3.opponents(M3.DESIGN['opponent_cycle'], n))):
            r.update(id=i % 64, opponent=o)
        rows[str(s)] = {'ppo':ppo} | {o:[r | {'opponent':o, 'id':i} for i, r in enumerate(contexts(s, f'm4-long-ppo-{o}', vt['ids'], DESIGN['contexts']))]
                                      for o in DESIGN['opponents']}
    write_json(out/'teams.json', {'ids':vt['ids'],'families':vt['families']}); write_json(out/'rows.json', rows)
    return seal(out, {'schema':'m4-long-ppo-basis-v1','design':DESIGN,'sources':{n:file_hash(ROOT/n) for n in SOURCES},
                      'reserved_panel':binding(RESERVED),'final_family_games':0})


def load(basis):
    m = archive.manifest(basis/'run-manifest.json'); require(m['design'] == DESIGN, 'Long-PPO design changed')
    return m, archive.strict_json(archive.checked(m['artifacts']['teams.json'])), archive.strict_json(archive.checked(m['artifacts']['rows.json']))


def teacher_final(seed, parent, accepted, corpora, dex):
    """The teacher-512 final with its PPO optimizer moments and cursor, under its saved contract."""
    warm_dir = TEACHER/'warm'/f'ancestry-{seed}'
    models, optimizer, _, _ = T.warmed(seed, warm_dir, parent, accepted)
    run = archive.manifest(TEACHER/'runs'/f'ancestry-{seed}'/'run-manifest.json')
    saved = archive.manifest(archive.checked(run['final_checkpoint']))['contract']
    _, _, _, _, _, _, work_arm, m_arm, _ = T.candidate_context(seed, warm_dir)
    pool = pikapro_tactical_pool(work_arm, binding(M3.PLAN), corpora, purpose='train')
    try:
        _, cursor = tactical_learning.restore(archive.checked(run['final_checkpoint']), models, optimizer, pool, saved, dex, config=m_arm['learner'])
    finally:
        pool.close()
    require(parameter_hash(models['learner']) == run['final_version'], 'Teacher final drift')
    return models, optimizer, cursor, saved, work_arm, m_arm, run


def train(basis, seed, out):
    out = fresh_output(out); out.mkdir(parents=True); started = time.perf_counter()
    _, _, rows = load(basis); rows = rows[str(seed)]['ppo']
    parent, accepted, proposal, corpora = assets(open_corpora=True); dex = archive.strict_json(archive.checked(proposal['dex']))
    models, optimizer, cursor, ct, work_arm, m_arm, run = teacher_final(seed, parent, accepted, corpora, dex)
    from scripts.selfplay_train_loop import pikapro_corrections
    tactical_learning.audit_corrections = pikapro_corrections
    pool = pikapro_tactical_pool(work_arm, binding(M3.PLAN), corpora, purpose='train'); log = []; marks = {}
    try:
        for k in range(DESIGN['extra_rounds']):
            r = tactical_learning.rollout(out/f'round-{24+k:03}', pool, models, optimizer, rows[64*k:64*(k+1)], m_arm, ct, cursor, float('inf'))
            cursor = r['cursor']; log.append({x:r[x] for x in ('games','samples','learning','timing','checkpoint','cursor')})
            if 24+k+1 in DESIGN['checkpoints']:
                marks[str(24+k+1)] = {'checkpoint':r['checkpoint'],'version':parameter_hash(models['learner'])}
            print(f'long {seed} round {24+k} steps={cursor["steps"]} {time.perf_counter()-started:.0f}s', flush=True)
    finally:
        pool.close()
    write_json(out/'rounds.json', log)
    return seal(out, {'schema':'m4-long-ppo-training-v1','basis':binding(basis/'run-manifest.json'),'ancestry':seed,'contract':ct,
                      'start':binding(TEACHER/'runs'/f'ancestry-{seed}'/'run-manifest.json'),'checkpoints':marks,
                      'seconds':time.perf_counter()-started,'final_family_games':0})


def policy(seed, arm, root, parent, accepted, corpora, dex):
    if arm == 'parent':
        models, _, _ = stage_models(parent, accepted, seed, 'final'); M3.typeless(models); return models['learner']
    models, optimizer, _, ct, work_arm, m_arm, run = teacher_final(seed, parent, accepted, corpora, dex)
    if arm == 'round-24':
        return models['learner']
    tm = archive.manifest(root/'runs'/f'ancestry-{seed}'/'run-manifest.json'); mark = tm['checkpoints'][arm.split('-')[1]]
    pool = pikapro_tactical_pool(work_arm, binding(M3.PLAN), corpora, purpose='train')
    try:
        tactical_learning.restore(archive.checked(mark['checkpoint']), models, optimizer, pool, tm['contract'], dex, config=m_arm['learner'])
    finally:
        pool.close()
    require(parameter_hash(models['learner']) == mark['version'], f'{arm} drift')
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
    return seal(out, {'schema':'m4-long-ppo-play-v1','basis':binding(basis/'run-manifest.json'),'seed':seed,
                      'seconds':time.perf_counter()-started,'final_family_games':0})


def analyze(basis, root, out):
    out = fresh_output(out); out.mkdir(parents=True); _, teams, rows = load(basis); sc = {}
    for s in sorted(rows):
        m = archive.manifest(root/'evaluation'/f'ancestry-{s}'/'run-manifest.json'); sc[s] = archive.strict_json(archive.checked(m['artifacts']['scores.json']))
    report = {'absolute':{k:float(np.mean([x for s in sc for x in sc[s][k]])) for k in sc[next(iter(sc))]}}
    for opp in DESIGN['opponents']:
        for a, b in (('round-96', 'round-24'), ('round-48', 'round-24'), ('round-96', 'parent'), ('round-24', 'parent')):
            units = [{'seed':int(s),'families':[teams['families'][teams['ids'][k]] for k in r['teams']],'learner_side':r['learner_side'],
                      'context_id':r['context_id'],'value':x-y} for s in sc for r, x, y in zip(rows[s][opp], sc[s][f'{a}|{opp}'], sc[s][f'{b}|{opp}'])]
            iv = family_interval(units, seed=2026112602); report[f'{a}_minus_{b}|{opp}'] = {k:iv[k] for k in ('mean','lower95','upper95','per_seed')}
    write_json(out/'report.json', report)
    return seal(out, {'schema':'m4-long-ppo-report-v1','basis':binding(basis/'run-manifest.json'),'final_family_games':0})


def main():
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest='action', required=True)
    c = sub.add_parser('prepare'); c.add_argument('--out', required=True, type=Path)
    c = sub.add_parser('train'); c.add_argument('--basis', required=True, type=Path); c.add_argument('--ancestry', required=True, type=int); c.add_argument('--out', required=True, type=Path)
    c = sub.add_parser('evaluate'); c.add_argument('--basis', required=True, type=Path); c.add_argument('--root', required=True, type=Path)
    c.add_argument('--ancestry', required=True, type=int); c.add_argument('--out', required=True, type=Path)
    c = sub.add_parser('analyze'); c.add_argument('--basis', required=True, type=Path); c.add_argument('--root', required=True, type=Path); c.add_argument('--out', required=True, type=Path)
    a = p.parse_args()
    if a.action == 'prepare':
        print(prepare(a.out))
    elif a.action == 'train':
        print(train(a.basis.resolve(), a.ancestry, a.out))
    elif a.action == 'evaluate':
        print(evaluate(a.basis.resolve(), a.root.resolve(), a.ancestry, a.out))
    else:
        print(analyze(a.basis.resolve(), a.root.resolve(), a.out))


if __name__ == '__main__':
    main()
