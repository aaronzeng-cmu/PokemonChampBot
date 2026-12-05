"""Milestone 4 teacher development, diagnostic: where does teacher-512 still trail the original heuristic?

Repeats the localization study's phase swaps (scripts/selfplay_m4_errors.py: arms p3bs/none, preview, replacement,
opening, middle, endgame, heuristic) with each original ancestry's teacher-512 final as the learner, on the same
frozen contexts (tmp/selfplay-m4-errors-01/basis, the value diagnostic's 96 spent training families, Pikapro).
The unswapped arm is labeled 'p3bs' in the results for code reuse; here it is teacher-512. The reserved 64-family
panel is not used. Diagnostic only.
"""
import argparse
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.doubles.selfplay import archival_contract as archive  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output, seal  # noqa: E402
from src.doubles.selfplay.pikapro_env import pikapro_tactical_pool  # noqa: E402
from src.doubles.selfplay.preview_study import assets  # noqa: E402
from src.doubles.selfplay.provenance import write_json  # noqa: E402
from src.doubles.selfplay.tactical_learning import TacticalCollector  # noqa: E402
import scripts.selfplay_m3_pools as M3  # noqa: E402
import scripts.selfplay_m4_errors as E  # noqa: E402
from scripts.selfplay_m4_long_ppo import teacher_final  # noqa: E402
from scripts.selfplay_m4_teacher_strength import typeless_opponents  # noqa: E402

BASIS = ROOT/'tmp/selfplay-m4-errors-01/basis'


def play(seed, out):
    out = fresh_output(out); out.mkdir(parents=True); started = time.perf_counter()
    _, teams, rows = E.load(BASIS); rows = rows[str(seed)]
    parent, accepted, proposal, corpora = assets(open_corpora=True); dex = archive.strict_json(archive.checked(proposal['dex']))
    models, _, _, _, _, _, run = teacher_final(seed, parent, accepted, corpora, dex)
    plan = archive.manifest(M3.PLAN); work = proposal | {'sources':plan['sources'],'source_digest':plan['source_digest']}
    pool = pikapro_tactical_pool(M3.pool_with(work, 'train', teams['ids'], teams['families']), binding(M3.PLAN), corpora, purpose='train')
    results = {}
    try:
        for arm in E.ARMS:
            t0 = time.perf_counter(); tally = {}; scores = []
            for i in range(0, len(rows), 64):
                part = rows[i:i+64]; batch = TacticalCollector(pool, pool.ids, models, part, dex=dex)
                typeless_opponents(batch.policy); batch.policy = E.Swap(batch.policy, arm, tally)
                games = batch.finish(float('inf')); scores += [(g['rewards'][r['learner_side']]+1)/2 for r, g in zip(part, games, strict=True)]
            results[arm] = {'scores':scores,'tally':[tally[r['id']] for r in rows],'seconds':time.perf_counter()-t0}
            print(f'{seed} {arm} score={np.mean(scores):.4f} swapped={sum(t["swapped"] for t in tally.values())} {time.perf_counter()-t0:.0f}s', flush=True)
    finally:
        pool.close()
    write_json(out/'results.json', results)
    return seal(out, {'schema':'m4-teacher-error-play-v1','basis':binding(BASIS/'run-manifest.json'),'ancestry':seed,
                      'learner':binding(ROOT/'tmp/selfplay-m4-teacher-01/runs'/f'ancestry-{seed}'/'run-manifest.json'),
                      'wall_seconds':time.perf_counter()-started,'final_family_games':0})


def main():
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest='action', required=True)
    c = sub.add_parser('play'); c.add_argument('--ancestry', required=True, type=int); c.add_argument('--out', required=True, type=Path)
    c = sub.add_parser('analyze'); c.add_argument('--runs', required=True, type=Path); c.add_argument('--out', required=True, type=Path)
    a = p.parse_args()
    if a.action == 'play':
        print(play(a.ancestry, a.out))
    else:
        print(E.analyze(BASIS.resolve(), a.runs.resolve(), a.out))


if __name__ == '__main__':
    main()
