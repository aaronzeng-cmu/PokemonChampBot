"""Milestone 4 teacher development, diagnostic: does a preview-focused imitation stage close the preview gap?

From each original ancestry's teacher-512 final: 512 supervised steps (batch 64, separate AdamW, PPO moments untouched)
on preview-only original-heuristic labels, from P3BS-visited preview states in the critic comparison's training games
(the 128 milestone 3 pool families; disjoint from the reserved panel). The tuned policy plays exactly the long-PPO
diagnostic's evaluation contexts (tmp/selfplay-m4-longppo-01/basis, 96 spent families, both opponents, Pikapro), so it
pairs with that study's stored round-24 (teacher-512) scores. Diagnostic only.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.doubles.selfplay import archival_contract as archive  # noqa: E402
from src.doubles.selfplay.batched_pilot import optimizer_for  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output, seal  # noqa: E402
from src.doubles.selfplay.diverse_coordinates import canonical  # noqa: E402
from src.doubles.selfplay.diverse_opponents import JointHeuristic  # noqa: E402
from src.doubles.selfplay.pikapro_env import pikapro_tactical_pool  # noqa: E402
from src.doubles.selfplay.preview_study import assets  # noqa: E402
from src.doubles.selfplay.protect_branches import family_interval  # noqa: E402
from src.doubles.selfplay.provenance import digest, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402
from src.doubles.selfplay.smoke_model import from_json, parameter_hash  # noqa: E402
from src.doubles.selfplay.smoke_ppo import state_hash  # noqa: E402
from src.doubles.selfplay.tactical_features import encode  # noqa: E402
from src.doubles.selfplay.tactical_learning import TacticalCollector  # noqa: E402
from src.doubles.selfplay.tactical_supervision import TeacherSample, episode_partition, warm_start  # noqa: E402
import scripts.selfplay_m3_pools as M3  # noqa: E402
import scripts.selfplay_m4_critic as C  # noqa: E402
import scripts.selfplay_m4_long_ppo as LP  # noqa: E402
from scripts.selfplay_m4_teacher_strength import typeless_opponents  # noqa: E402

LONG = ROOT/'tmp/selfplay-m4-longppo-01'; STATES = ROOT/'tmp/selfplay-m4-critic-01'
STAGE = {'steps':512,'batch':64,'microbatch':8,'validation_modulus':5,'seed':2026112661,'cap':4096}


def preview_samples(seed, model, dex):
    _, teams, rows = C.load(STATES/'basis'); rows = rows[str(seed)]
    fams, team_ids = LP.reserved(); used = {teams['ids'][k] for r in rows for k in r['teams']}
    require(not (used & team_ids), 'Reserved team in preview-state source')
    heuristic = JointHeuristic(dex); out, seen = [], {}
    for i in range(0, len(rows), 64):
        for r in rows[i:i+64]:
            g = C.read_game(STATES/'games'/f'ancestry-{seed}'/f'games-{i:04}'/'games'/f'game-{r["id"]}.json.gz')
            for s in [r['learner_side']] + ([1-r['learner_side']] if r['opponent'] == 'current' else []):
                for t in g['trajectories'][s]:
                    if t['phase'] != 'preview':
                        continue
                    actor = from_json(t['actor']); chart = canonical(actor); h = heuristic.decision(actor).candidate
                    q = [0.]*len(chart.actor.preview_orders); q[chart.to_canonical[h]] = 1.
                    part = episode_partition(r['context_id'], STAGE['seed'], STAGE['validation_modulus']); key = digest(chart.actor.as_json())
                    if seen.setdefault(key, part) != part:
                        continue
                    out.append(TeacherSample(encode(chart.actor, model.config), tuple(q), r['context_id'], part, key))
    order = sorted(range(len(out)), key=lambda k: digest(['m4-preview-teacher', seed, out[k].canonical_sha256, k]))
    return [out[k] for k in order[:STAGE['cap']]]


def tune(seed, out):
    out = fresh_output(out); out.mkdir(parents=True); started = time.perf_counter()
    parent, accepted, proposal, corpora = assets(open_corpora=True); dex = archive.strict_json(archive.checked(proposal['dex']))
    models, optimizer, cursor, ct, work_arm, m_arm, run = LP.teacher_final(seed, parent, accepted, corpora, dex)
    samples = preview_samples(seed, models['learner'], dex); before = state_hash(optimizer.state_dict())
    supervised = optimizer_for(models['learner'], parent['learner'])
    metrics = warm_start(models['learner'], supervised, samples, {'teacher_steps':STAGE['steps'],'teacher_batch':STAGE['batch'],
                         'teacher_microbatch':STAGE['microbatch'],'teacher_seed':STAGE['seed']})
    require(state_hash(optimizer.state_dict()) == before, 'Preview stage changed PPO moments')
    import torch
    torch.save(models['learner'].state_dict(), out/'learner.pt')
    write_json(out/'metrics.json', {k:v for k, v in metrics.items() if k != 'steps'} | {'samples':len(samples),
               'validation_samples':sum(s.partition == 'validation' for s in samples)})
    return seal(out, {'schema':'m4-preview-teacher-v1','ancestry':seed,'stage':STAGE,'start':binding(ROOT/'tmp/selfplay-m4-teacher-01/runs'/f'ancestry-{seed}'/'run-manifest.json'),
                      'version':parameter_hash(models['learner']),'seconds':time.perf_counter()-started,'final_family_games':0})


def evaluate(seed, tuned, out):
    out = fresh_output(out); out.mkdir(parents=True); started = time.perf_counter()
    _, teams, rows = LP.load(LONG/'basis'); rows = rows[str(seed)]
    parent, accepted, proposal, corpora = assets(open_corpora=True); dex = archive.strict_json(archive.checked(proposal['dex']))
    models, _, _, _, _, _, _ = LP.teacher_final(seed, parent, accepted, corpora, dex)
    import torch
    tm = archive.manifest(Path(tuned)/'run-manifest.json'); models['learner'].load_state_dict(torch.load(archive.checked(tm['artifacts']['learner.pt']), weights_only=True))
    require(parameter_hash(models['learner']) == tm['version'], 'Tuned policy drift')
    plan = archive.manifest(M3.PLAN); work = proposal | {'sources':plan['sources'],'source_digest':plan['source_digest']}
    pool = pikapro_tactical_pool(M3.pool_with(work, 'train', teams['ids'], teams['families']), binding(M3.PLAN), corpora, purpose='train'); scores = {}
    try:
        for opp in LP.DESIGN['opponents']:
            ev = rows[opp]; got = []
            for i in range(0, len(ev), 64):
                part = ev[i:i+64]; batch = TacticalCollector(pool, pool.ids, {'learner':models['learner']}, part, dex=dex)
                typeless_opponents(batch.policy); games = batch.finish(float('inf'))
                got += [(g['rewards'][r['learner_side']]+1)/2 for r, g in zip(part, games, strict=True)]
            scores[f'preview|{opp}'] = got; print(f'{seed} preview-tuned vs {opp} score={np.mean(got):.4f}', flush=True)
    finally:
        pool.close()
    write_json(out/'scores.json', scores)
    return seal(out, {'schema':'m4-preview-teacher-play-v1','ancestry':seed,'tuned':binding(Path(tuned)/'run-manifest.json'),
                      'contexts':binding(LONG/'basis'/'run-manifest.json'),'seconds':time.perf_counter()-started,'final_family_games':0})


def analyze(root, out):
    out = fresh_output(out); out.mkdir(parents=True); _, teams, rows = LP.load(LONG/'basis'); sc = {}
    for s in sorted(rows):
        base = archive.strict_json(archive.checked(archive.manifest(LONG/'evaluation'/f'ancestry-{s}'/'run-manifest.json')['artifacts']['scores.json']))
        new = archive.strict_json(archive.checked(archive.manifest(root/'evaluation'/f'ancestry-{s}'/'run-manifest.json')['artifacts']['scores.json']))
        sc[s] = base | new
    report = {'absolute':{k:float(np.mean([x for s in sc for x in sc[s][k]])) for k in ('parent|heuristic','round-24|heuristic','preview|heuristic',
                                                                                      'parent|variant','round-24|variant','preview|variant')}}
    for opp in LP.DESIGN['opponents']:
        for a, b in (('preview', 'round-24'), ('preview', 'parent')):
            units = [{'seed':int(s),'families':[teams['families'][teams['ids'][k]] for k in r['teams']],'learner_side':r['learner_side'],
                      'context_id':r['context_id'],'value':x-y} for s in sc for r, x, y in zip(rows[s][opp], sc[s][f'{a}|{opp}'], sc[s][f'{b}|{opp}'])]
            iv = family_interval(units, seed=2026112662); report[f'{a}_minus_{b}|{opp}'] = {k:iv[k] for k in ('mean','lower95','upper95','per_seed')}
    write_json(out/'report.json', report)
    return seal(out, {'schema':'m4-preview-teacher-report-v1','final_family_games':0})


def main():
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest='action', required=True)
    c = sub.add_parser('tune'); c.add_argument('--ancestry', required=True, type=int); c.add_argument('--out', required=True, type=Path)
    c = sub.add_parser('evaluate'); c.add_argument('--ancestry', required=True, type=int); c.add_argument('--tuned', required=True, type=Path); c.add_argument('--out', required=True, type=Path)
    c = sub.add_parser('analyze'); c.add_argument('--root', required=True, type=Path); c.add_argument('--out', required=True, type=Path)
    a = p.parse_args()
    if a.action == 'tune':
        print(tune(a.ancestry, a.out))
    elif a.action == 'evaluate':
        print(evaluate(a.ancestry, a.tuned.resolve(), a.out))
    else:
        print(analyze(a.root.resolve(), a.out))


if __name__ == '__main__':
    main()
