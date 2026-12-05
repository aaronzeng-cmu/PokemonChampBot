"""Release complete paired scores from the audited, immutable P3BY game receipts."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.doubles.selfplay import archival_contract as archive
from src.doubles.selfplay.campaign_preparation import binding, fresh_output, seal
from src.doubles.selfplay.preview_study import summary
from src.doubles.selfplay.provenance import write_json
from src.doubles.selfplay.restricted_capability import require


def complete_summary(statistics, rule_pin, original):
    # The frozen job wrote the rule pin into the same key as the score row.
    # Verify the original payload and release the missing row under its own key.
    require('interval' in statistics['selector'] and 'score' in statistics['selector']
            and json.loads(json.dumps(statistics | {'selector': rule_pin}, allow_nan=False)) == original,
            'Recomputed preview statistics disagree with the worker summary')
    return statistics | {'selector_rule': rule_pin}


def report(audit_path, out):
    audit = archive.manifest(audit_path)
    require(audit['schema'] == 'p3by-preview-passive-audit-v1'
            and audit['new_games'] == audit['new_optimizer_steps'] == audit['final_family_games'] == 0,
            'Audited preview evidence required')
    result_path = archive.checked(audit['study'])
    result = archive.envelope(result_path)
    plan = archive.manifest(archive.checked(result['plan']))
    original_pin = result['artifacts']['summary.json']
    original = archive.strict_json(archive.checked(original_pin))
    rule_pin = result['artifacts']['selector/run-manifest.json']
    dev = []
    for key in plan['checkpoints']:
        dev.extend(archive.strict_json(archive.checked(result['artifacts'][f'development/{key}/outcomes.json'])))
    scores = complete_summary(summary(dev), rule_pin, original)
    require(scores['decision'] == result['decision'] == audit['decision']
            and scores['actual_unique_development_games'] == result['development_games'],
            'Preview decision or game count changed while releasing scores')
    out = fresh_output(out)
    out.mkdir()
    write_json(out/'summary.json', scores)
    return seal(out, {'schema': 'p3by-preview-complete-report-v1', 'audit': binding(audit_path),
        'original_worker_summary': original_pin, 'source': binding(Path(__file__)), 'decision': scores['decision'],
        'new_games': 0, 'new_optimizer_steps': 0, 'final_family_games': 0})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    print(report(args.audit.resolve(), args.out.resolve()), flush=True)
