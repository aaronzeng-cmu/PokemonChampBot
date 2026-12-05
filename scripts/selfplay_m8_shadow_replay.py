"""Milestone 8 step 1: replay a recorded Champions Doubles journal in no-input shadow mode."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.battle_helper.dex import get_dex  # noqa: E402
from src.battle_helper.direct_ingress import replay_direct_helper_source  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output  # noqa: E402
from src.doubles.selfplay.champions_shadow_adapter import (  # noqa: E402
    ChampionsSlotV2ShadowAdapter,
    DEFAULT_RELEASE,
)
from src.doubles.selfplay.provenance import write_json  # noqa: E402


DEFAULT_SESSION = ROOT / 'logs/direct_reader/20261001_151135_dbcd11ce'


def run(out: Path, session: Path, release: Path) -> Path:
    started = time.perf_counter()
    dex = get_dex()
    adapter = ChampionsSlotV2ShadowAdapter(release, dex=dex, greedy=True)
    source = replay_direct_helper_source(session, dex)

    records = []
    phase_counts = Counter()
    fallback_counts = Counter()
    latencies = []

    for idx in range(source.preferred_start_index, len(source)):
        spec = source.seek(idx)
        if spec is None:
            fallback_counts['missing_snapshot'] += 1
            continue
        rec = adapter.recommend(spec.snapshot)
        records.append({'step': idx} | asdict(rec))
        phase_counts[rec.phase] += 1
        if rec.fallback_reason is not None:
            fallback_counts[rec.fallback_reason] += 1
        else:
            latencies.append(rec.latency_ms)

    out = fresh_output(out)
    out.mkdir(parents=True)
    report_path = out / 'report.json'
    write_json(report_path, {
        'schema': 'm8-champions-shadow-replay-v1',
        'release_manifest': binding(release),
        'session': str(session),
        'total_compact_steps': len(source),
        'preferred_start_index': source.preferred_start_index,
        'steps_replayed': len(records),
        'recommendations_emitted': len(latencies),
        'phase_counts': dict(phase_counts),
        'fallback_counts': dict(fallback_counts),
        'decision_p95_ms': float(np.quantile(latencies, 0.95)) if latencies else None,
        'decision_p99_ms': float(np.quantile(latencies, 0.99)) if latencies else None,
        'sample_recommendations': [r for r in records if r['command'] is not None][:12],
        'no_input_shadow_only': True,
        'wall_seconds': time.perf_counter() - started,
    })
    write_json(out / 'trace.json', records)
    print(f'M8 shadow replay: steps={len(records)}, recommendations={len(latencies)}, '
          f'phases={dict(phase_counts)}, fallbacks={dict(fallback_counts)}, '
          f'p95_ms={float(np.quantile(latencies, 0.95)) if latencies else None}', flush=True)
    return report_path


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=ROOT / 'tmp/m8-goal-slot-v2-shadow-01')
    p.add_argument('--session', type=Path, default=DEFAULT_SESSION)
    p.add_argument('--release', type=Path, default=DEFAULT_RELEASE)
    args = p.parse_args()
    print(run(args.out, args.session, args.release), flush=True)
