"""Milestone 2 groundwork: the project's ordinary collector on Pikapro versus the pinned reference.

Collects parent-versus-heuristic games for the same training rows on both engines with the
standard ``defensive_pilot.collect`` path (P3BS ancestry 1). It compares semantic game hashes
and reports wall time per engine.
"""
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.doubles.selfplay import archival_contract as archive  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding  # noqa: E402
from src.doubles.selfplay.defensive_pilot import collect, store_games  # noqa: E402
from src.doubles.selfplay.diverse_design import contexts  # noqa: E402
from src.doubles.selfplay.pikapro_env import pikapro_tactical_pool  # noqa: E402
from src.doubles.selfplay.preview_study import assets, with_ancestry  # noqa: E402
from src.doubles.selfplay.tactical_protocol import TacticalPool  # noqa: E402

PLAN = ROOT/'tmp/selfplay-p3cc-play-01/basis/run-manifest.json'


def main(out, games=24):
    out = Path(out); out.mkdir(parents=True, exist_ok=False)
    plan = archive.manifest(PLAN); parent, accepted, proposal, corpora = assets(open_corpora=True)
    work = proposal | {'sources':plan['sources'],'source_digest':plan['source_digest']}
    dex = archive.strict_json(archive.checked(proposal['dex'])); train = proposal['pool']['selected']['train']
    seed = parent['design']['training_seeds'][0]
    rows = contexts(seed, 'm2-collect-parity', train, games)
    for i,r in enumerate(rows):
        r.update(id=i, opponent='heuristic')
    result = {}
    def run(model):
        for name,factory in (('reference', lambda: TacticalPool(work, binding(PLAN), corpora, purpose='train')),
                             ('pikapro', lambda: pikapro_tactical_pool(work, binding(PLAN), corpora, purpose='train'))):
            folder = out/name; folder.mkdir()
            pool = factory(); started = time.perf_counter()
            try:
                batch, done, timing = collect(folder, pool, {'learner':model}, rows, dex, float('inf'))
                index,_ = store_games(folder, batch, done)
            finally:
                pool.close()
            result[name] = {'seconds':time.perf_counter()-started,'semantic':[r['semantic_sha256'] for r in index],
                            'decisions':sum(r['actor_decisions'] for r in index),'boundaries':sum(r['boundaries'] for r in index),
                            'metrics':getattr(pool.adapter.pool,'metrics',None)}
    with_ancestry(parent, accepted, seed, run)
    same = [a==b for a,b in zip(result['reference']['semantic'], result['pikapro']['semantic'])]
    report = {'games':games,'identical_games':sum(same),'identical':same,
              'seconds':{k:v['seconds'] for k,v in result.items()},'decisions':{k:v['decisions'] for k,v in result.items()},
              'pikapro_metrics':result['pikapro']['metrics']}
    (out/'report.json').write_text(json.dumps(report, indent=1))
    return report


if __name__ == '__main__':
    r = main(sys.argv[1], int(sys.argv[2]) if len(sys.argv)>2 else 24)
    print(json.dumps({k:v for k,v in r.items() if k!='identical'}, indent=1))
