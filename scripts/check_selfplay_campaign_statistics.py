"""Reconcile frozen diagnostic shards and seal the proposed 22-cell complement."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.audit_selfplay_admission import verify_manifest
from scripts.audit_selfplay_flinch_audit import FIELDS
from scripts.audit_selfplay_transitions import source_check
from scripts.check_selfplay_gen5 import references
from src.doubles.selfplay.campaign_preparation import (
    SOURCES, binding, fresh_output, read_preparation, seal)
from src.doubles.selfplay.campaign_statistics import evaluate, sample
from src.doubles.selfplay.closed_driver import strict_json
from src.doubles.selfplay.provenance import write_json


class ShardLedger:
    """Require whole exact partitions, independent of completion/arrival order."""
    def __init__(self, schedule, shards):
        self.rows = {r['id']: r for r in schedule['games']}
        self.expected = {tuple(s['ids']) for s in shards}
        if len(self.expected) != len(shards):
            raise ValueError('Repeated frozen partition')
        self.seen = set()

    def add(self, rows):
        ids = tuple(r['id'] for r in rows)
        if ids not in self.expected or ids in self.seen:
            raise ValueError('Missing, duplicated or substituted whole shard')
        if any(r != self.rows.get(r['id']) for r in rows):
            raise ValueError('Seed/policy/roster/row substitution')
        self.seen.add(ids)

    def finish(self):
        if self.seen != self.expected:
            raise ValueError('Missing frozen shards; no partial-family pass')


def validate_run(m, rows, build):
    n = m['projected_boundaries']
    if (m['schema'] != 'native-continuous-gen5-run-v1' or m['errors'] != 0
            or m['build'] != build or m['complete_diagnostic_games'] != len(rows)
            or m['gen5_previews'] != len(rows) or m['gen5_entries'] != len(rows)
            or m.get('legal_prefixes', 0) or m['native_training_teams_admitted'] != 0
            or m['admission_games'] != 0 or m['admission_boundaries'] != 0
            or any(m[k] != n for k in FIELDS)
            or any(m[k] != 2 * n for k in ('full_actor_sides', 'full_dto_sides', 'snapshot_actor_sides'))
            or m['flinch_boundary'] != n or m['flinch_restored_boundaries'] != n):
        raise ValueError('Clean full actor/state/journal/word/flinch/restored comparison required')
    needed = set(SOURCES) | {'scripts/selfplay_moonblast_policy.js'}
    if any('source/' + name not in m['artifacts'] for name in needed):
        raise ValueError('Complete campaign implementation source bindings required')
    source_check(m)


def check(out, preparation, runs):
    out = fresh_output(out)
    frozen, schedule = read_preparation(preparation)
    ledger = ShardLedger(schedule, frozen['shards'])
    results, bound_runs = [], []
    total_boundaries = total_words = 0
    for path in runs:
        m = verify_manifest(path)
        rows = strict_json(Path(m['artifacts']['schedule.json']['path']))['games']
        ledger.add(rows)
        validate_run(m, rows, frozen['build'])
        local = []
        for row, game in zip(rows, references(Path(m['artifacts']['reference.jsonl']['path'])), strict=True):
            if game['id'] != row['id']:
                raise ValueError('Reference/row identity disagreement')
            local.append(sample(game))
        if (sum(s['boundaries'] for s in local) != m['projected_boundaries']
                or sum(s['unique_words'] for s in local) != m['unique_post_entry_words']):
            raise ValueError('Missing or duplicated reference boundaries/words')
        results.extend(local)
        total_boundaries += m['projected_boundaries']
        total_words += m['unique_post_entry_words']
        bound_runs.append(binding(path))
    ledger.finish()
    # Stable order makes arbitrary shard arrival order reproduce identical output.
    order = {r['id']: i for i, r in enumerate(schedule['games'])}
    results.sort(key=lambda s: order[s['id']])
    statistics = evaluate(results)
    if statistics['boundaries'] != total_boundaries or statistics['unique_words'] != total_words:
        raise ValueError('Aggregate accounting disagreement')
    out.mkdir(parents=True)
    write_json(out / 'samples.json', results)
    write_json(out / 'statistics.json', statistics)
    shutil.copyfile(Path(frozen['artifacts']['schedule.json']['path']), out / 'schedule.json')
    for name in SOURCES:
        p = out / 'source' / name
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, p)
    payload = {'schema': 'pending-ordinary-campaign-statistics-v1',
               'preparation': binding(preparation), 'runs': bound_runs,
               'build': frozen['build'], 'review_status': 'pending_independent_review',
               'admission_campaign_allowed': False, 'all_frozen_shards_accounted': True,
               **{k: v for k, v in statistics.items() if k not in ('schema', 'tests')}}
    path = seal(out, payload)
    # The seal above covers copied material; external manifests are additionally
    # checked on read by the release auditor. No success bit authorizes admission.
    verify_manifest(path)
    print(json.dumps({k: v for k, v in payload.items() if k not in ('runs', 'preparation')}))
    return path


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--preparation', type=Path, required=True)
    p.add_argument('--runs', type=Path, nargs='+', required=True)
    a = p.parse_args()
    check(a.out, a.preparation, a.runs)
