"""Index synchronized evidence for offline review; screenshots are not atomic state."""
from collections import deque
import argparse
import json
from pathlib import Path

from src.cv_bridge.direct_hud_adapter import normalize_snapshot, normalize_battle_info_panels
from src.battle_helper.recording_archive import open_recorded_events


def prior_observation(history, capture_started_ns, max_age_ns):
    """Choose only evidence received before capture started, never a future value."""
    for event in reversed(history):
        timestamp = event['host_monotonic_ns']
        if timestamp <= capture_started_ns:
            if capture_started_ns - timestamp > max_age_ns or event['kind'].endswith('unavailable'):
                return None
            return event
    return None


def index_session(session: Path, output: Path) -> dict:
    histories = {key: deque(maxlen=64) for key in ('hud', 'info', 'text')}
    channels = {'hud_snapshot_candidate': 'hud', 'hud_unavailable': 'hud',
                'battle_info_candidate': 'info', 'battle_info_unavailable': 'info',
                'ui_text_snapshot': 'text'}
    failure_kinds = {'error', 'overflow', 'host_error', 'agent_error', 'invalid_message',
                     'sequence_gap', 'cleanup_error', 'storage_limit'}
    failed, sequence, last_time, frames, paired, finished = False, 0, -1, 0, 0, False
    with open_recorded_events(session) as source, output.open('x', encoding='utf-8') as target:
        for line in source:
            event = json.loads(line)
            if event['sequence'] != sequence + 1 or event['host_monotonic_ns'] < last_time:
                failed = True
            sequence, last_time = event['sequence'], event['host_monotonic_ns']
            kind = event['kind']
            if kind in failure_kinds or (kind == 'detached' and not event['payload'].get('expected')):
                failed = True
            if kind == 'finished':
                finished = True
                failed |= bool(event['payload'].get('failed'))
            if kind in channels:
                histories[channels[kind]].append(event)
            if kind != 'reference_frame':
                continue
            frame = event['payload']
            started = frame['capture_started_ns']
            selected = {key: prior_observation(history, started, 2_500_000_000 if key == 'text' else 1_500_000_000)
                        for key, history in histories.items()}
            hud = info = None
            try:
                if selected['hud']:
                    hud = normalize_snapshot(selected['hud']['payload'])
                if selected['info']:
                    info = normalize_battle_info_panels(selected['info']['payload'])
            except (ValueError, TypeError, KeyError, AttributeError):
                hud = info = None
            reference = {'frame': frame['file'], 'capture_started_ns': started,
                         'capture_finished_ns': frame['capture_finished_ns'],
                         'journal_sequence': event['sequence'],
                         'source_sequences': {k: e['sequence'] if e else None for k, e in selected.items()},
                         'source_age_ms': {k: (started-e['host_monotonic_ns'])/1e6 if e else None for k,e in selected.items()},
                         'hud': hud, 'info_panels': info,
                         'ui_text_count': (
                             len(selected['text']['payload']['texts'])
                             if selected['text'] and isinstance(
                                 selected['text']['payload'].get('texts'), list)
                             else (selected['text']['payload'].get('textCount')
                                   or selected['text']['payload'].get('text_count'))
                             if selected['text'] else None
                         ),
                         'atomic': False, 'state_authority': False, 'integrity_failed_so_far': failed}
            target.write(json.dumps(reference, ensure_ascii=False) + '\n')
            frames += 1
            paired += int(all(selected.values()))
    return {'frames': frames, 'frames_with_all_three_sources': paired,
            'finished': finished, 'integrity_failed': failed, 'state_authority': False,
            'note': 'Pairs are nearby observations, not proof that every label was visible. Read full text using source_sequences.text in events.jsonl.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    output = args.output or args.session / 'frame_index.jsonl'
    report = index_session(args.session, output)
    with output.with_suffix('.summary.json').open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2)
    print(json.dumps(report))
    return int(report['integrity_failed'] or not report['finished'])


if __name__ == '__main__':
    raise SystemExit(main())
