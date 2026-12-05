"""Milestone 4 teacher development, diagnostic: does a 4x larger PPO batch per update break the PPO plateau?

The critic carries no value signal, so PPO advantages are returns minus a constant and each 64-game update is noisy.
From each original ancestry's teacher-512 final (24 rounds): 24 more PPO rounds of 256 games each (4x the games per
optimizer step; same 2 epochs, standard opponent cycle, historical 32 teams, milestone 3 control law otherwise), so 48
optimizer steps like the long-PPO round-48 checkpoint, on 4x the data. Checkpoints after 12 and 24 big rounds play
exactly the long-PPO evaluation contexts (96 spent families, heuristic and variant) and the helper contexts of the
hybrid-helper diagnostic (independent helper-max-damage-v1), paired with those studies' stored round-48 scores.
The reserved panel is not used. Diagnostic only.
"""
import argparse
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.doubles.selfplay import archival_contract as archive, experiment_storage, tactical_learning  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output, seal  # noqa: E402
from src.doubles.selfplay.diverse_design import contexts  # noqa: E402
from src.doubles.selfplay.helper_opponent import HelperMaxDamage  # noqa: E402
from src.doubles.selfplay.pikapro_env import pikapro_tactical_pool  # noqa: E402
from src.doubles.selfplay.preview_study import assets  # noqa: E402
from src.doubles.selfplay.protect_branches import family_interval  # noqa: E402
from src.doubles.selfplay.provenance import write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402
from src.doubles.selfplay.smoke_model import parameter_hash  # noqa: E402
from src.doubles.selfplay.tactical_learning import TacticalCollector  # noqa: E402
import scripts.selfplay_m3_pools as M3  # noqa: E402
import scripts.selfplay_m4_crossplay as X  # noqa: E402
import scripts.selfplay_m4_long_ppo as LP  # noqa: E402
from scripts.selfplay_m4_teacher_strength import typeless_opponents  # noqa: E402

LONG = ROOT/'tmp/selfplay-m4-longppo-01'; HELPER = ROOT/'tmp/selfplay-m4-hybrid-helper-01'
GAMES = 256; ROUNDS = 24; MARKS = (12, 24); ARMS = ('big-12', 'big-24')


class ChunkedWriter(experiment_storage.GameWriter):
    """The stored-game contract bounds one write to 64 games; a 256-game round appends four exact chunks in order."""

    def append(self, rows, games):
        for i in range(0, len(rows), experiment_storage.MAX_EVALUATION_CHUNK):
            super().append(rows[i:i+experiment_storage.MAX_EVALUATION_CHUNK], games[i:i+experiment_storage.MAX_EVALUATION_CHUNK])


def _read(folder, rows, records):
    """read_batch bounds one read to 64 games and checks each receipt; read the 256-game index in exact chunks."""
    n = experiment_storage.MAX_EVALUATION_CHUNK; require(len(rows) == len(records), 'Bounded exact evaluation batch required')
    return [g for i in range(0, len(rows), n) for g in experiment_storage.read_batch(folder, rows[i:i+n], records[i:i+n])]


def train(seed, out):
    out = fresh_output(out); out.mkdir(parents=True); started = time.perf_counter()
    parent, accepted, proposal, corpora = assets(open_corpora=True); dex = archive.strict_json(archive.checked(proposal['dex']))
    t3 = archive.strict_json(archive.checked(archive.manifest(M3.ROOT/'tmp/selfplay-m3-pools-01/basis/run-manifest.json')['artifacts']['teams.json']))
    _, team_ids = LP.reserved(); require(not (team_ids & set(t3['historical'])), 'Reserved team in PPO pool')
    models, optimizer, cursor, ct, work_arm, m_arm, run = LP.teacher_final(seed, parent, accepted, corpora, dex)
    n = GAMES*ROUNDS; rows = M3.balanced(contexts(seed, 'm4-big-batch', list(t3['historical']), n))
    for i, (r, o) in enumerate(zip(rows, M3.opponents(M3.DESIGN['opponent_cycle'], n))):
        r.update(id=i % GAMES, opponent=o)
    from scripts.selfplay_train_loop import pikapro_corrections
    tactical_learning.audit_corrections = pikapro_corrections
    tactical_learning.GameWriter = ChunkedWriter; tactical_learning.read_batch = _read
    pool = pikapro_tactical_pool(work_arm, binding(M3.PLAN), corpora, purpose='train'); log = []; marks = {}
    try:
        for k in range(ROUNDS):
            r = tactical_learning.rollout(out/f'big-{k:03}', pool, models, optimizer, rows[GAMES*k:GAMES*(k+1)], m_arm, ct, cursor, float('inf'))
            cursor = r['cursor']; log.append({x:r[x] for x in ('games','samples','learning','timing','checkpoint','cursor')})
            if k+1 in MARKS:
                marks[f'big-{k+1}'] = {'checkpoint':r['checkpoint'],'version':parameter_hash(models['learner'])}
            print(f'big {seed} round {k} games={cursor["games"]} steps={cursor["steps"]} {time.perf_counter()-started:.0f}s', flush=True)
    finally:
        pool.close()
    write_json(out/'rounds.json', log)
    return seal(out, {'schema':'m4-big-batch-training-v1','ancestry':seed,'games_per_round':GAMES,'contract':ct,'checkpoints':marks,
                      'seconds':time.perf_counter()-started,'final_family_games':0})


def policies(seed, run_dir, parent, accepted, corpora, dex):
    tm = archive.manifest(Path(run_dir)/'run-manifest.json'); out = {}
    for arm in ARMS:
        models, optimizer, _, _, work_arm, m_arm, _ = LP.teacher_final(seed, parent, accepted, corpora, dex); mark = tm['checkpoints'][arm]
        pool = pikapro_tactical_pool(work_arm, binding(M3.PLAN), corpora, purpose='train')
        try:
            tactical_learning.restore(archive.checked(mark['checkpoint']), models, optimizer, pool, tm['contract'], dex, config=m_arm['learner'])
        finally:
            pool.close()
        require(parameter_hash(models['learner']) == mark['version'], f'{arm} drift'); out[arm] = models['learner']
    return out


def evaluate(seed, run_dir, out):
    out = fresh_output(out); out.mkdir(parents=True); started = time.perf_counter()
    _, teams, rows = LP.load(LONG/'basis'); rows = rows[str(seed)]
    parent, accepted, proposal, corpora = assets(open_corpora=True); dex = archive.strict_json(archive.checked(proposal['dex']))
    pols = policies(seed, run_dir, parent, accepted, corpora, dex)
    plan = archive.manifest(M3.PLAN); work = proposal | {'sources':plan['sources'],'source_digest':plan['source_digest']}
    pool = pikapro_tactical_pool(M3.pool_with(work, 'train', teams['ids'], teams['families']), binding(M3.PLAN), corpora, purpose='train')
    helper = HelperMaxDamage(dex); scores = {}
    try:
        for arm in ARMS:
            for opp in LP.DESIGN['opponents'] + ['helper']:
                ev = rows['heuristic' if opp == 'helper' else opp]; got = []
                for i in range(0, len(ev), 64):
                    part = ev[i:i+64]; batch = TacticalCollector(pool, pool.ids, {'learner':pols[arm]}, part, dex=dex)
                    typeless_opponents(batch.policy)
                    if opp == 'helper':
                        batch.policy = X.HelperSide(batch.policy, helper)
                    games = batch.finish(float('inf'))
                    got += [(g['rewards'][r['learner_side']]+1)/2 for r, g in zip(part, games, strict=True)]
                scores[f'{arm}|{opp}'] = got; print(f'{seed} {arm} vs {opp} score={np.mean(got):.4f} {time.perf_counter()-started:.0f}s', flush=True)
    finally:
        pool.close(); stats = {'helper_calls':helper.calls,'helper_failures':helper.failures}; helper.close()
    write_json(out/'scores.json', scores | {'_helper':stats})
    return seal(out, {'schema':'m4-big-batch-play-v1','ancestry':seed,'contexts':binding(LONG/'basis'/'run-manifest.json'),
                      'seconds':time.perf_counter()-started,'final_family_games':0})


def analyze(root, out):
    out = fresh_output(out); out.mkdir(parents=True); _, teams, rows = LP.load(LONG/'basis'); sc = {}
    for s in sorted(rows):
        base = archive.strict_json(archive.checked(archive.manifest(LONG/'evaluation'/f'ancestry-{s}'/'run-manifest.json')['artifacts']['scores.json']))
        hp = archive.strict_json(archive.checked(archive.manifest(HELPER/'runs'/f'ancestry-{s}'/'run-manifest.json')['artifacts']['results.json']))
        new = archive.strict_json(archive.checked(archive.manifest(root/'evaluation'/f'ancestry-{s}'/'run-manifest.json')['artifacts']['scores.json']))
        sc[s] = base | {f'{a}|helper':hp[a]['scores'] for a in ('parent', 'round-24', 'round-48')} | new
    opps = LP.DESIGN['opponents'] + ['helper']
    report = {'helper':{s:sc[s]['_helper'] for s in sc},
              'absolute':{f'{a}|{o}':float(np.mean([x for s in sc for x in sc[s][f'{a}|{o}']])) for a in ('parent','round-24','round-48')+ARMS for o in opps}}
    for opp in opps:
        ev = 'heuristic' if opp == 'helper' else opp
        for a, b in (('big-24', 'round-48'), ('big-12', 'round-48'), ('big-24', 'round-24'), ('big-24', 'parent')):
            units = [{'seed':int(s),'families':[teams['families'][teams['ids'][k]] for k in r['teams']],'learner_side':r['learner_side'],
                      'context_id':r['context_id'],'value':x-y} for s in sc for r, x, y in zip(rows[s][ev], sc[s][f'{a}|{opp}'], sc[s][f'{b}|{opp}'])]
            iv = family_interval(units, seed=2026112668); report[f'{a}_minus_{b}|{opp}'] = {k:iv[k] for k in ('mean','lower95','upper95','per_seed')}
    write_json(out/'report.json', report)
    return seal(out, {'schema':'m4-big-batch-report-v1','final_family_games':0})


def main():
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest='action', required=True)
    c = sub.add_parser('train'); c.add_argument('--ancestry', required=True, type=int); c.add_argument('--out', required=True, type=Path)
    c = sub.add_parser('evaluate'); c.add_argument('--ancestry', required=True, type=int); c.add_argument('--run', required=True, type=Path); c.add_argument('--out', required=True, type=Path)
    c = sub.add_parser('analyze'); c.add_argument('--root', required=True, type=Path); c.add_argument('--out', required=True, type=Path)
    a = p.parse_args()
    if a.action == 'train':
        print(train(a.ancestry, a.out))
    elif a.action == 'evaluate':
        print(evaluate(a.ancestry, a.run.resolve(), a.out))
    else:
        print(analyze(a.root.resolve(), a.out))


if __name__ == '__main__':
    main()
