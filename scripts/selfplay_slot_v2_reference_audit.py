"""Audit pinned-reference NativeSlotPolicyV2 games and replay a fixed spent-family fixture in a fresh process."""
from __future__ import annotations

import argparse
from collections import Counter
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import selfplay_m3_pools as pools  # noqa: E402
from scripts.selfplay_native_teacher import settings  # noqa: E402
from scripts.selfplay_occupied_reference_audit import DamageErrors, audit_arm  # noqa: E402
from scripts.selfplay_occupied_reference_bench import OPPONENTS  # noqa: E402
from scripts.selfplay_slot_v2_reference_bench import (  # noqa: E402
    _reserved_all,
    behavior_version,
    load_frozen_slot_v2,
    play_slot_v2,
)
from src.doubles.selfplay import archival_contract as archive, experiment_storage as storage, fast_path  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output  # noqa: E402
from src.doubles.selfplay.helper_opponent import HelperMaxDamage  # noqa: E402
from src.doubles.selfplay.provenance import file_hash, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402


ARMS = ('slot_v2', 'p3bs')


def pilot(out: Path, report_path: Path) -> Path:
    started = time.perf_counter()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    fast_path.enable()
    report = archive.strict_json(report_path)
    plan = archive.strict_json(archive.checked(report['plan']))
    spent = archive.strict_json(archive.checked(plan['spent_scope']))
    teams = spent['teams']
    aliases, excluded = _reserved_all()
    require(plan['final_family_games'] == report['final_family_games'] == 0
            and aliases.isdisjoint(teams['families'].values()) and excluded.isdisjoint(teams['ids'])
            and all(file_hash(ROOT / path) == sha for path, sha in plan['sources'].items()),
            'Cold replay requires the exact spent-family reference pilot')

    parent, dex, corpora, work, pin = settings()
    device = plan['device']
    require(device == parent['design']['device'] and work['build'] == plan['engine'], 'Reference runtime or engine changed')
    pk, model, layout, _, ckpt_path = load_frozen_slot_v2(archive.checked(plan['candidate_report']), device)
    require(behavior_version(model) == plan['learner']
            and binding(ckpt_path) == plan['candidate_checkpoint'],
            'Frozen NativeSlotPolicyV2 artifact changed')

    work = pools.pool_with(work, 'train', teams['ids'], teams['families'])
    out = fresh_output(out)
    out.mkdir(parents=True)
    coverage, replays, causes = {}, {}, []
    replayed_games = 0
    replayed_decisions = 0
    max_log_prob_diff = 0.0
    max_value_diff = 0.0
    for name in OPPONENTS:
        folder = out / name
        folder.mkdir()
        coverage[name] = {arm: Counter() for arm in ARMS}
        replays[name] = {}
        for seed, rows in plan['rows'].items():
            rows = [dict(row, opponent='heuristic' if name == 'helper' else name) for row in rows]
            scope = report_path.parent / name / seed
            for arm in ARMS:
                receipt = report['opponents'][name][seed][arm]
                helper = HelperMaxDamage(dex, visible_gender=True) if name == 'helper' else None
                if helper is not None:
                    helper.service = DamageErrors(helper.service)
                try:
                    records, counts = audit_arm(scope / arm / 'games', rows, receipt, target=None, helper=helper)
                    if helper is not None:
                        require((helper.calls, helper.failures) == (receipt['helper_calls'], receipt['helper_failures']),
                                'Reference helper fallback count changed in the fresh process')
                        causes.extend({'ancestry': seed, 'arm': arm, 'queries': key[0], 'exception': key[1],
                                       'message': key[2], 'count': count}
                                      for key, count in helper.service.errors.items())
                finally:
                    if helper is not None:
                        helper.close()
                coverage[name][arm].update(counts)
                if arm == 'slot_v2':
                    # Replay 1 CTS + 1 OTS battle per ancestry & opponent (18 battles total) in this fresh process.
                    sample = [next(row for row in rows if row['mode'] == mode) for mode in ('cts', 'ots')]
                    result = play_slot_v2(folder / seed, sample, work, pin, corpora, dex, name, started + 600,
                                          pk=pk, model=model, layout=layout)
                    restored = storage.checked_index(folder / seed / 'games', sample)
                    original = {record['id']: record for record in records}
                    orig_games = storage.read_batch(scope / arm / 'games', sample, [original[r['id']] for r in sample])
                    repl_games = storage.read_batch(folder / seed / 'games', sample, restored)
                    for rec, orig_g, repl_g in zip(restored, orig_games, repl_games, strict=True):
                        orig = original[rec['id']]
                        require(rec['semantic_sha256'] == orig['semantic_sha256']
                                and rec['rewards'] == orig['rewards']
                                and rec['boundaries'] == orig['boundaries']
                                and rec['actor_decisions'] == orig['actor_decisions']
                                and rec['behavior_version'] == orig['behavior_version'],
                                'Fresh pinned-reference replay produced a different semantic game trace')
                        for side in (0, 1):
                            for a, b in zip(orig_g['trajectories'][side], repl_g['trajectories'][side], strict=True):
                                require(a['candidate'] == b['candidate'] and a['phase'] == b['phase']
                                        and a['policy_version'] == b['policy_version'],
                                        'Fresh replay decision differed')
                                max_log_prob_diff = max(
                                    max_log_prob_diff,
                                    abs(float(a['old_log_probability']) - float(b['old_log_probability'])),
                                )
                                max_value_diff = max(
                                    max_value_diff,
                                    abs(float(a['old_value']) - float(b['old_value'])),
                                )
                                replayed_decisions += 1
                    require(max_log_prob_diff < 1e-4 and max_value_diff < 1e-4,
                            f'Cold replay numerical drift exceeded 1e-4: lp={max_log_prob_diff}, v={max_value_diff}')
                    replays[name][seed] = result['index']
                    replayed_games += len(sample)

    path = out / 'report.json'
    write_json(path, {
        'pilot': binding(report_path),
        'replays': replays,
        'replayed_games': replayed_games,
        'replayed_decisions': replayed_decisions,
        'max_log_prob_diff': max_log_prob_diff,
        'max_value_diff': max_value_diff,
        'coverage': coverage,
        'damage_fallbacks': causes,
        'final_family_games': 0,
        'wall_seconds': time.perf_counter() - started,
    })
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--pilot', type=Path, required=True)
    args = parser.parse_args()
    print(pilot(args.out, args.pilot), flush=True)
