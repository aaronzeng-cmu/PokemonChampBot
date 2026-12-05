"""Milestone 4 matched training test: PPO with a public-information baseline in the advantages (spent families).

Follows the archived-batch diagnostic (docs/selfplay/M4_BASELINE_VARIANCE.md). The public material and tempo baseline
cut the learner's mean squared advantage to 0.78 of the inherited critic's. This tests whether that becomes strength.

- **Start and rows.** Each original ancestry's teacher-512 final, then exactly the long-PPO diagnostic's first 24
  training rounds (its stored ``ppo`` rows), under the milestone 3 control law at the archived settings (pool width 6,
  inference cap 12, microbatch 16). The fast path and encoding reuse are on; both are byte-identical.
- **Arms.** ``control`` uses the trainer's advantages unchanged, and must reproduce the long-PPO round-48 checkpoint
  bit for bit, which proves the match. ``public`` is identical except that each learner sample's advantage is
  recomputed by the same GAE (gamma 1, lambda 0.95) with the frozen public baseline (2p-1) in place of the critic's
  value. Value targets, behavior re-verification, the update and its audit are unchanged.
- **Baseline.** The value diagnostic's features and phase split (preview, non-preview), fitted once on all 18,432
  archived large-batch learner trajectories (teacher-512 PPO on the historical 32 teams) and frozen before training.
- **Evaluation.** ``public-48`` plays the long-PPO evaluation contexts (96 spent families, 384 per ancestry and
  opponent, original heuristic and conservative variant) and the hybrid-helper diagnostic's helper contexts. Scores
  are paired with the stored ``round-48`` scores.
- **Frozen reading.** ``public-48`` - ``round-48`` of at least +2 points against the heuristic and the variant, and at
  least -1 against the helper, earns the owner's staged longer continuation on spent teams. Otherwise the public
  baseline does not turn into strength at this budget.

The reserved panel is not used. Diagnostic only.
"""
import argparse
from dataclasses import replace
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.doubles.selfplay import archival_contract as archive, fast_path, tactical_learning  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output, seal  # noqa: E402
from src.doubles.selfplay.helper_opponent import HelperMaxDamage  # noqa: E402
from src.doubles.selfplay.pikapro_env import pikapro_tactical_pool  # noqa: E402
from src.doubles.selfplay.preview_study import assets  # noqa: E402
from src.doubles.selfplay.protect_branches import family_interval  # noqa: E402
from src.doubles.selfplay.provenance import write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402
from src.doubles.selfplay.smoke_model import parameter_hash  # noqa: E402
from src.doubles.selfplay.smoke_ppo import gae  # noqa: E402
from src.doubles.selfplay.tactical_learning import TacticalCollector  # noqa: E402
import scripts.selfplay_m3_pools as M3  # noqa: E402
import scripts.selfplay_m4_baseline_variance as BV  # noqa: E402
import scripts.selfplay_m4_crossplay as X  # noqa: E402
import scripts.selfplay_m4_long_ppo as LP  # noqa: E402
import scripts.selfplay_m4_value as V  # noqa: E402
from scripts.selfplay_m4_teacher_strength import typeless_opponents  # noqa: E402

LONG = ROOT/'tmp/selfplay-m4-longppo-01'; HELPER = ROOT/'tmp/selfplay-m4-hybrid-helper-01'; ROUNDS = 24


def fit(out):
    out = fresh_output(out); out.mkdir(parents=True); fast_path.enable(); games = BV.load(BV.ROUNDS); w = {}
    for preview in (True, False):
        phase = 'preview' if preview else 'move'
        rows = [(x, (g['z']+1)/2) for g in games for x, p in zip(g['features'], g['preview']) if p == preview]
        w[phase] = V.logistic(V.design_matrix([r for r, _ in rows], phase), np.array([y for _, y in rows]), BV.L2).tolist()
    write_json(out/'baseline.json', {'weights':w, 'l2':BV.L2, 'games':len(games), 'source':str(BV.RUN.relative_to(ROOT))})
    return seal(out, {'schema':'m4-public-baseline-fit-v1', 'final_family_games':0})


def public_values(stream, side, w):
    out = []
    for t in stream:
        f = V.features(t['actor'], side); phase = 'preview' if t['actor']['phase'] == 'preview' else 'move'
        out.append(float(2*V.predict(np.array(w[phase]), V.design_matrix([f], phase))[0]-1))
    return out


def public_pack(original, w):
    """pack_and_audit unchanged (it verifies everything), then learner advantages recomputed with the public baseline."""
    def pack(models, pop, games, rows, config, **kwargs):
        samples, errors = original(models, pop, games, rows, config, **kwargs)
        if not kwargs.get('for_ppo', True):
            return samples, errors
        out, n = [], 0
        for row, game in zip(rows, games, strict=True):
            side = row['learner_side']; stream = game['trajectories'][side]
            require(pop.role((row['id'], side)) == 'learner', 'Learner side role')
            adv, _ = gae([t['reward'] for t in stream], public_values(stream, side, w), [t['terminated'] for t in stream],
                         config['gamma'], config['gae_lambda'])
            for t, a in zip(stream, adv, strict=True):
                s = samples[n]; require(s.side == side and s.phase == t['phase'], 'Sample order')
                out.append(replace(s, advantage=float(a))); n += 1
        require(n == len(samples), 'Every learner sample re-based')
        return out, errors
    return pack


def train(seed, arm, fitted, out):
    out = fresh_output(out); out.mkdir(parents=True); started = time.perf_counter()
    fast_path.enable(); fast_path.enable_encoding_cache()
    parent, accepted, proposal, corpora = assets(open_corpora=True); dex = archive.strict_json(archive.checked(proposal['dex']))
    _, _, rows = LP.load(LONG/'basis'); rows = rows[str(seed)]['ppo'][:64*ROUNDS]
    models, optimizer, cursor, ct, work_arm, m_arm, _ = LP.teacher_final(seed, parent, accepted, corpora, dex)
    from scripts.selfplay_train_loop import pikapro_corrections
    tactical_learning.audit_corrections = pikapro_corrections
    if arm == 'public':
        w = archive.strict_json(archive.checked(archive.manifest(Path(fitted)/'run-manifest.json')['artifacts']['baseline.json']))['weights']
        tactical_learning.pack_and_audit = public_pack(tactical_learning.pack_and_audit, w)
    pool = pikapro_tactical_pool(work_arm, binding(M3.PLAN), corpora, purpose='train'); log = []
    try:
        for k in range(ROUNDS):
            r = tactical_learning.rollout(out/f'round-{24+k:03}', pool, models, optimizer, rows[64*k:64*(k+1)], m_arm, ct, cursor, float('inf'))
            cursor = r['cursor']; log.append({x:r[x] for x in ('games', 'samples', 'learning', 'timing', 'checkpoint', 'cursor')})
            print(f'{arm} {seed} round {24+k} steps={cursor["steps"]} {time.perf_counter()-started:.0f}s', flush=True)
    finally:
        pool.close()
    final = parameter_hash(models['learner']); lm = archive.manifest(LONG/'runs'/f'ancestry-{seed}'/'run-manifest.json')
    reproduces = final == lm['checkpoints']['48']['version']
    if arm == 'control':
        require(reproduces, 'Control did not reproduce long-PPO round 48')
    write_json(out/'rounds.json', log)
    return seal(out, {'schema':'m4-public-baseline-training-v1', 'ancestry':seed, 'arm':arm, 'contract':ct, 'final_checkpoint':log[-1]['checkpoint'],
                      'final_version':final, 'reproduces_round_48':reproduces, 'fitted':binding(Path(fitted)/'run-manifest.json') if arm == 'public' else None,
                      'seconds':time.perf_counter()-started, 'final_family_games':0})


def evaluate(seed, run_dir, out):
    out = fresh_output(out); out.mkdir(parents=True); started = time.perf_counter(); fast_path.enable()
    _, teams, rows = LP.load(LONG/'basis'); rows = rows[str(seed)]
    parent, accepted, proposal, corpora = assets(open_corpora=True); dex = archive.strict_json(archive.checked(proposal['dex']))
    models, optimizer, _, _, work_arm, m_arm, _ = LP.teacher_final(seed, parent, accepted, corpora, dex)
    tm = archive.manifest(Path(run_dir)/'run-manifest.json')
    pool = pikapro_tactical_pool(work_arm, binding(M3.PLAN), corpora, purpose='train')
    try:
        tactical_learning.restore(archive.checked(tm['final_checkpoint']), models, optimizer, pool, tm['contract'], dex, config=m_arm['learner'])
    finally:
        pool.close()
    require(parameter_hash(models['learner']) == tm['final_version'], 'Public final drift')
    plan = archive.manifest(M3.PLAN); work = proposal | {'sources':plan['sources'], 'source_digest':plan['source_digest']}
    pool = pikapro_tactical_pool(M3.pool_with(work, 'train', teams['ids'], teams['families']), binding(M3.PLAN), corpora, purpose='train')
    helper = HelperMaxDamage(dex); scores = {}
    try:
        for opp in LP.DESIGN['opponents']+['helper']:
            ev = rows['heuristic' if opp == 'helper' else opp]; got = []
            for i in range(0, len(ev), 64):
                part = ev[i:i+64]; batch = TacticalCollector(pool, pool.ids, {'learner':models['learner']}, part, dex=dex)
                typeless_opponents(batch.policy)
                if opp == 'helper':
                    batch.policy = X.HelperSide(batch.policy, helper)
                games = batch.finish(float('inf')); got += [(g['rewards'][r['learner_side']]+1)/2 for r, g in zip(part, games, strict=True)]
            scores[f'public-48|{opp}'] = got; print(f'{seed} public-48 vs {opp} score={np.mean(got):.4f} {time.perf_counter()-started:.0f}s', flush=True)
    finally:
        pool.close(); stats = {'helper_calls':helper.calls, 'helper_failures':helper.failures}; helper.close()
    write_json(out/'scores.json', scores | {'_helper':stats})
    return seal(out, {'schema':'m4-public-baseline-play-v1', 'ancestry':seed, 'contexts':binding(LONG/'basis'/'run-manifest.json'),
                      'seconds':time.perf_counter()-started, 'final_family_games':0})


def analyze(root, out):
    out = fresh_output(out); out.mkdir(parents=True); _, teams, rows = LP.load(LONG/'basis'); sc = {}
    for s in sorted(rows):
        base = archive.strict_json(archive.checked(archive.manifest(LONG/'evaluation'/f'ancestry-{s}'/'run-manifest.json')['artifacts']['scores.json']))
        hp = archive.strict_json(archive.checked(archive.manifest(HELPER/'runs'/f'ancestry-{s}'/'run-manifest.json')['artifacts']['results.json']))
        new = archive.strict_json(archive.checked(archive.manifest(root/'evaluation'/f'ancestry-{s}'/'run-manifest.json')['artifacts']['scores.json']))
        sc[s] = base | {f'{a}|helper':hp[a]['scores'] for a in ('parent', 'round-24', 'round-48')} | new
    opps = LP.DESIGN['opponents']+['helper']
    report = {'absolute':{f'{a}|{o}':float(np.mean([x for s in sc for x in sc[s][f'{a}|{o}']])) for a in ('parent', 'round-24', 'round-48', 'public-48') for o in opps}}
    for opp in opps:
        ev = 'heuristic' if opp == 'helper' else opp
        for a, b in (('public-48', 'round-48'), ('public-48', 'round-24'), ('public-48', 'parent')):
            units = [{'seed':int(s), 'families':[teams['families'][teams['ids'][k]] for k in r['teams']], 'learner_side':r['learner_side'],
                      'context_id':r['context_id'], 'value':x-y} for s in sc for r, x, y in zip(rows[s][ev], sc[s][f'{a}|{opp}'], sc[s][f'{b}|{opp}'])]
            iv = family_interval(units, seed=2026112674); report[f'{a}_minus_{b}|{opp}'] = {k:iv[k] for k in ('mean', 'lower95', 'upper95', 'per_seed')}
    g = {o:report[f'public-48_minus_round-48|{o}']['mean'] for o in opps}
    report['reading'] = {'gains':g, 'earns_staged_continuation':g['heuristic'] >= .02 and g['variant'] >= .02 and g['helper'] >= -.01}
    write_json(out/'report.json', report)
    return seal(out, {'schema':'m4-public-baseline-report-v1', 'final_family_games':0})


def main():
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest='action', required=True)
    c = sub.add_parser('fit'); c.add_argument('--out', required=True, type=Path)
    c = sub.add_parser('train'); c.add_argument('--ancestry', required=True, type=int); c.add_argument('--arm', required=True, choices=('control', 'public'))
    c.add_argument('--fitted', type=Path); c.add_argument('--out', required=True, type=Path)
    c = sub.add_parser('evaluate'); c.add_argument('--ancestry', required=True, type=int); c.add_argument('--run', required=True, type=Path); c.add_argument('--out', required=True, type=Path)
    c = sub.add_parser('analyze'); c.add_argument('--root', required=True, type=Path); c.add_argument('--out', required=True, type=Path)
    a = p.parse_args()
    if a.action == 'fit':
        print(fit(a.out))
    elif a.action == 'train':
        print(train(a.ancestry, a.arm, a.fitted, a.out))
    elif a.action == 'evaluate':
        print(evaluate(a.ancestry, a.run.resolve(), a.out))
    else:
        print(analyze(a.root.resolve(), a.out))


if __name__ == '__main__':
    main()
