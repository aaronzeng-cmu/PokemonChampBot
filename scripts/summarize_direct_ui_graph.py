"""Summarize bounded UI graph captures without promoting them to battle state."""
import argparse
from collections import Counter
import json
from pathlib import Path


def summarize(session: Path) -> dict:
    counts, types, errors = Counter(), Counter(), Counter()
    fields = {}
    sequence, timestamp = 0, -1
    failed, finished = False, False
    with (session / 'events.jsonl').open(encoding='utf-8') as source:
        for line in source:
            event = json.loads(line)
            if event['sequence'] != sequence + 1 or event['host_monotonic_ns'] < timestamp:
                failed = True
            sequence, timestamp = event['sequence'], event['host_monotonic_ns']
            kind, payload = event['kind'], event['payload']
            if kind in {'error', 'overflow', 'host_error', 'agent_error', 'invalid_message',
                        'sequence_gap', 'cleanup_error', 'storage_limit'}:
                failed = True
            if kind == 'detached' and not payload.get('expected'):
                failed = True
            if kind == 'finished':
                finished = True
                failed |= bool(payload.get('failed'))
            if kind == 'battle_ui_graph_unavailable':
                counts['unavailable'] += 1
                errors[payload.get('reason', 'unknown')] += 1
            if kind != 'battle_ui_graph_candidate':
                continue
            counts['snapshots'] += 1
            counts['truncated_snapshots'] += bool(payload.get('truncated'))
            if payload.get('payload_form') == 'observation' or 'nodes' not in payload:
                counts['observation_payloads'] += 1
                continue
            for node in payload['nodes']:
                types[node.get('type', 'unresolved')] += 1
                if node.get('unavailable'):
                    errors[node['unavailable']] += 1
                    continue
                for name, value in node.get('fields', {}).items():
                    if 'unavailable' in value:
                        errors[value['unavailable']] += 1
                        continue
                    # Keep distinct observed encodings, including null references;
                    # object addresses are session-local evidence, not roster IDs.
                    encoded = json.dumps(value, sort_keys=True)
                    key = (name, encoded)
                    if key not in fields:
                        fields[key] = {'field': name, 'encoding': value,
                                       'first_sequence': sequence, 'object': node['object']}
    return {'counts': dict(counts), 'node_types': dict(types), 'errors': dict(errors),
            'field_observations': list(fields.values()), 'finished': finished,
            'integrity_failed': failed, 'state_authority': False,
            'note': 'Values may be hidden or stale in the UI. Raw prefixes are not decoded enums. No readiness or legal actions inferred.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = summarize(args.session)
    output = args.output or args.session / 'ui_graph_summary.json'
    with output.open('x', encoding='utf-8') as target:
        json.dump(result, target, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != 'field_observations'}))
    return int(result['integrity_failed'] or not result['finished'] or not result['counts'].get('snapshots'))


if __name__ == '__main__':
    raise SystemExit(main())
