"""Replay one local HUD journal into isolated, non-authoritative observations."""
import argparse
from collections import Counter
import json
from pathlib import Path

from src.cv_bridge.direct_hud_adapter import HudEvidenceAdapter, normalize_battle_info_panels


def replay(session: Path, output: Path) -> dict:
    adapter = HudEvidenceAdapter()
    counts = Counter()
    info_counts = Counter()
    samples = []
    previous = None
    with (session / 'events.jsonl').open(encoding='utf-8') as source, output.open('x', encoding='utf-8') as target:
        for line in source:
            event = json.loads(line)
            adapter.consume(event)
            snapshot = adapter.snapshot(event['host_monotonic_ns'])
            if event['kind'] == 'battle_info_candidate':
                if adapter.failed:
                    info_counts['rejected_journal_failure'] += 1
                    continue
                try:
                    info = normalize_battle_info_panels(event['payload'])
                    info_counts.update(panel['status'] for panel in info)
                    target.write(json.dumps({'journal_sequence': event['sequence'], 'kind': 'battle_info',
                                            'panels': info, 'state_authority': False}, ensure_ascii=False) + '\n')
                except (ValueError, TypeError, AttributeError):
                    info_counts['invalid'] += 1
            if event['kind'] in {'hud_snapshot_candidate', 'hud_unavailable', 'finished'}:
                counts[snapshot['status']] += 1
                result = {'journal_sequence': event['sequence'], **snapshot}
                target.write(json.dumps(result, ensure_ascii=False) + '\n')
                content = json.dumps(snapshot['items'], sort_keys=True)
                if content != previous:
                    samples.append(result)
                    previous = content
    return {'counts': dict(counts), 'info_counts': dict(info_counts), 'integrity_failed': adapter.failed,
            'changed_observations': len(samples), 'samples': samples, 'state_authority': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = replay(args.session, args.output)
    report_path = args.output.with_suffix('.summary.json')
    with report_path.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
    print(json.dumps({k: v for k, v in report.items() if k != 'samples'}))
    return int(report['integrity_failed'])


if __name__ == '__main__':
    raise SystemExit(main())
