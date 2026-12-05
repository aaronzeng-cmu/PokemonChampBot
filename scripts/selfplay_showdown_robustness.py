"""Milestone 7 step 1 robustness: timer, reconnect, forfeits and a timeout on the local Showdown server.

Scenarios (P3BS against the project's original heuristic, both through PolicyHandler):
  timer         both clients turn the battle timer on; games must finish normally
  reconnect     P3BS's websocket is dropped after its 3rd decision; it must rejoin, rebuild its view from the
                replayed log and finish with valid choices
  forfeit-self  P3BS forfeits after its 3rd decision
  forfeit-opp   the opponent forfeits after its 3rd decision
  stall         timer on; P3BS withholds one decision past the turn limit (the server's timeout rule decides)
"""
import argparse
import asyncio
import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/'tmp/vgc-reset-research-20261125/package'))

from config.regulation import REGULATION  # noqa: E402
from src.doubles.selfplay import archival_contract as archive, pikapro_env as P  # noqa: E402
from src.doubles.selfplay.competence_assets import stage_models  # noqa: E402
from src.doubles.selfplay.diverse_opponents import JointHeuristic  # noqa: E402
from src.doubles.selfplay.diverse_projector import Projector  # noqa: E402
from src.doubles.selfplay.preview_study import assets  # noqa: E402
from src.doubles.selfplay.provenance import write_json  # noqa: E402
from src.doubles.selfplay.showdown_agent import PolicyHandler  # noqa: E402
import scripts.selfplay_m3_pools as M3  # noqa: E402
from scripts.selfplay_showdown_local import sampler  # noqa: E402


class Hooked(PolicyHandler):
    """PolicyHandler with a scenario action after the k-th decision."""

    def __init__(self, *a, action=None, at=3, stall=0., **k):
        super().__init__(*a, **k); self.action, self.at, self.stall, self.client, self.fired = action, at, stall, None, []
        self.opens = {}

    def open(self, room):
        self.opens[room.id] = self.opens.get(room.id, 0)+1; super().open(room)

    async def choose(self, rooms):
        out = []
        for room in rooms:
            n = room.state['stats']['decisions']
            if self.action == 'stall' and n == self.at and not self.fired:
                self.fired.append(('stall', room.id, time.time())); await asyncio.sleep(self.stall)
            if self.action == 'forfeit' and n == self.at and not self.fired:
                self.fired.append(('forfeit', room.id, time.time())); await self.client.send('/forfeit', room.id); out.append(None); continue
            out.append(self._choose(room))
            if self.action == 'reconnect' and room.state['stats']['decisions'] == self.at and not self.fired:
                ws = self.client._ws; self.fired.append(('reconnect', room.id, time.time(), ws is not None))
                if ws is not None:
                    asyncio.ensure_future(ws.close())   # drop the live connection; the client reconnects and rejoins
        return out


async def run(args, out):
    from pikapro.showdown import ShowdownClient
    parent, accepted, proposal, corpora = assets(open_corpora=True)
    dex = archive.strict_json(archive.checked(proposal['dex'])); build = archive.strict_json(archive.checked(proposal['build']))
    models, _, _ = stage_models(parent, accepted, args.ancestry, 'final'); M3.typeless(models)
    train = proposal['pool']['selected']['train']; rng = random.Random(args.seed); fmt = REGULATION.doubles_format
    bridge = P.ViewBridge(build['engine_root']); projector = Projector(dex); rows = []; log = []
    plan = [(k, n) for k, n in [('timer', 2), ('reconnect', 2), ('forfeit-self', 2), ('forfeit-opp', 2), ('stall', 1)]
            if args.scenarios is None or k in args.scenarios]
    try:
        for scenario, n in plan:
            for g in range(n):
                a, b = rng.sample(range(len(train)), 2)
                packed = bridge.call({'op':'pack','format_id':fmt,'teams':[corpora['train'].runtime_team(train[a]), corpora['train'].runtime_team(train[b])]})['packed']
                mine = {'reconnect':'reconnect','forfeit-self':'forfeit','stall':'stall'}.get(scenario)
                me = Hooked(bridge, projector, sampler(models['learner'], args.seed*1000+len(rows)), packed[0], packed[0], fmt, dex, log=log,
                            action=mine, stall=args.stall, at=args.at)
                h = JointHeuristic(dex)
                opp = Hooked(bridge, projector, lambda actor: h.decision(actor).candidate, packed[1], packed[1], fmt, dex, log=log,
                             action='forfeit' if scenario == 'forfeit-opp' else None)
                timer = scenario in ('timer', 'stall'); names = (f'p3bs-r{args.seed}-{len(rows)}', f'opp-r{args.seed}-{len(rows)}')
                t0 = time.perf_counter()
                async with ShowdownClient(names[0], server=args.server, handler=me, timer=timer) as A, \
                           ShowdownClient(names[1], server=args.server, handler=opp, timer=timer) as B:
                    me.client, opp.client = A, B
                    accept = asyncio.create_task(B.accept_challenges(names[0], n=1, team=packed[1], format=fmt))
                    ra = (await A.challenge(names[1], fmt, packed[0], n=1))[0]; rb = (await accept)[0]
                row = {'scenario':scenario,'game':g,'won':getattr(ra, 'won', None),'opponent_won':getattr(rb, 'won', None),
                       'turns':getattr(ra, 'turns', None),'reason':str(getattr(ra, 'reason', None)),'fallbacks':getattr(ra, 'fallbacks', None),
                       'invalid':getattr(ra, 'invalid', None),'extras':getattr(ra, 'extras', None),'fired':me.fired+opp.fired,'opens':dict(me.opens),
                       'seconds':time.perf_counter()-t0}
                rows.append(row); print(json.dumps(row, default=str), flush=True)
    finally:
        bridge.close()
    write_json(out/'results.json', rows); write_json(out/'decisions.json', log)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True, type=Path); p.add_argument('--ancestry', type=int, default=2026103001)
    p.add_argument('--seed', type=int, default=301); p.add_argument('--server', default='localhost:8123')
    p.add_argument('--stall', type=float, default=150.); p.add_argument('--scenarios', nargs='*')
    p.add_argument('--at', type=int, default=3)
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=False)
    asyncio.run(run(a, a.out))


if __name__ == '__main__':
    main()
