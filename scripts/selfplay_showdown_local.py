"""Milestone 7 step 1: the frozen P3BS policy over the actual Showdown protocol on a local server.

Server: tmp/showdown-server-aa6d5f0 (smogon/pokemon-showdown at the pinned engine commit aa6d5f0, sim/data/lib
byte-identical to the pinned engine), started with
  node pokemon-showdown start --no-security 8123     (config.js binds 127.0.0.1 only)
Opponents: the project's original heuristic (same view pipeline) or Pikapro's independent simple_heuristics.
Records every decision, rejection ([Invalid choice] / [Unavailable choice]), fallback ('default') and result.
"""
import argparse
import asyncio
import json
from pathlib import Path
import random
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/'tmp/vgc-reset-research-20261125/package'))

from config.regulation import REGULATION  # noqa: E402
from src.doubles.selfplay import archival_contract as archive, pikapro_env as P  # noqa: E402
from src.doubles.selfplay.competence_assets import stage_models  # noqa: E402
from src.doubles.selfplay.defensive_evidence import fixed_actors  # noqa: E402
from src.doubles.selfplay.diverse_opponents import JointHeuristic  # noqa: E402
from src.doubles.selfplay.diverse_projector import Projector  # noqa: E402
from src.doubles.selfplay.preview_study import assets  # noqa: E402
from src.doubles.selfplay.provenance import write_json  # noqa: E402
from src.doubles.selfplay.showdown_agent import PolicyHandler  # noqa: E402
import scripts.selfplay_m3_pools as M3  # noqa: E402


def sampler(model, seed):
    rng = np.random.default_rng(seed)
    def decide(actor):
        logp, _ = fixed_actors(model, [actor])[0]; p = np.exp(logp-logp.max()); p /= p.sum()
        return int(rng.choice(len(p), p=p))
    return decide


async def series(args, out):
    from pikapro.showdown import ShowdownClient, SessionHandler
    parent, accepted, proposal, corpora = assets(open_corpora=True)
    dex = archive.strict_json(archive.checked(proposal['dex'])); build = archive.strict_json(archive.checked(proposal['build']))
    models, _, _ = stage_models(parent, accepted, args.ancestry, 'final'); M3.typeless(models)
    train = proposal['pool']['selected']['train']; rng = random.Random(args.seed); fmt = REGULATION.doubles_format
    bridge = P.ViewBridge(build['engine_root']); projector = Projector(dex); results = []; log = []
    try:
        for g in range(args.games):
            a, b = rng.sample(range(len(train)), 2)
            packed = bridge.call({'op':'pack','format_id':fmt,'teams':[corpora['train'].runtime_team(train[a]),
                                                                        corpora['train'].runtime_team(train[b])]})['packed']
            me = PolicyHandler(bridge, projector, sampler(models['learner'], args.seed*1000+g), packed[0], packed[0], fmt, dex, log=log)
            if args.opponent == 'heuristic':
                h = JointHeuristic(dex)
                opp = PolicyHandler(bridge, projector, lambda actor: h.decision(actor).candidate, packed[1], packed[1], fmt, dex, log=log)
            else:
                opp = SessionHandler('simple_heuristics')
            t0 = time.perf_counter()
            async with ShowdownClient(f'p3bs-{args.seed}-{g}', server=args.server, handler=me) as A, \
                       ShowdownClient(f'opp-{args.seed}-{g}', server=args.server, handler=opp) as B:
                accept = asyncio.create_task(B.accept_challenges(f'p3bs-{args.seed}-{g}', n=1, team=packed[1], format=fmt))
                ra = (await A.challenge(f'opp-{args.seed}-{g}', fmt, packed[0], n=1))[0]; rb = (await accept)[0]
            row = {'game':g,'teams':[train[a], train[b]],'won':getattr(ra, 'won', None),'turns':getattr(ra, 'turns', None),
                   'fallbacks':getattr(ra, 'fallbacks', None),'extras':getattr(ra, 'extras', None),'error':str(getattr(ra, 'error', None)),
                   'opponent_won':getattr(rb, 'won', None),'seconds':time.perf_counter()-t0}
            results.append(row); print(json.dumps(row, default=str), flush=True)
    finally:
        bridge.close()
    write_json(out/'results.json', results); write_json(out/'decisions.json', log)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True, type=Path); p.add_argument('--games', type=int, default=4)
    p.add_argument('--opponent', choices=('heuristic','simple_heuristics'), default='heuristic')
    p.add_argument('--ancestry', type=int, default=2026103001); p.add_argument('--seed', type=int, default=1)
    p.add_argument('--server', default='localhost:8123')
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=False)
    asyncio.run(series(a, a.out))


if __name__ == '__main__':
    main()
