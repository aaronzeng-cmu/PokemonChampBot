"""Stream memory evidence into combined shadow packets; does not run OCR or inputs."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re

from scripts.summarize_direct_reader import parse_direct_event
from src.cv_bridge.direct_text import plain_text
from src.cv_bridge.direct_legality import legality_snapshot
from src.cv_bridge.direct_observation import (
    DirectObservationAdapter, PopupEpisodeTracker, popup_candidate,
    reconcile_action_restriction,
)
from src.cv_bridge.direct_tracker_ingest import (
    DirectBattleIdentityResolver,
    DirectTrackerShadowAdapter,
)
from src.battle_helper.recording_archive import open_recorded_events

_REPLAY_LIFECYCLE_KINDS = frozenset({
    'detached', 'finished', 'operator_stop', 'interrupted',
    'error', 'overflow', 'sequence_gap', 'agent_error', 'invalid_message',
    'host_error', 'cleanup_error', 'storage_limit', 'reference_frame_error',
    'integrity_failed',
})
_REPLAY_INTEGRITY_KINDS = frozenset({
    'error', 'overflow', 'sequence_gap', 'agent_error', 'invalid_message',
    'host_error', 'cleanup_error', 'storage_limit', 'reference_frame_error',
    'integrity_failed',
})


def _finish_is_successful(event):
    """Return whether a finished record satisfies the recorder contract."""
    if event.get('kind') != 'finished':
        return False
    payload = event.get('payload') if isinstance(event.get('payload'), dict) else {}
    return (
        payload.get('ready') is True
        and payload.get('failed') is False
        and type(payload.get('exit_code')) is int
        and payload.get('exit_code') == 0
    )


def _event_integrity_reason(event):
    kind = event.get('kind')
    payload = event.get('payload') if isinstance(event.get('payload'), dict) else {}
    if kind in _REPLAY_INTEGRITY_KINDS:
        return kind
    if kind == 'detached' and payload.get('expected') is not True:
        return 'unexpected_detach'
    if kind == 'finished' and not _finish_is_successful(event):
        return 'unsuccessful_finish'
    return None


def _event_is_integrity_failure(event):
    return _event_integrity_reason(event) is not None


def _recording_metadata(session: Path) -> tuple[str | None, str | None]:
    """Return the session id and build metadata hash without retaining the journal."""
    session_id = session.name
    metadata_fingerprint = None
    with open_recorded_events(session) as source:
        for line in source:
            event = json.loads(line)
            if event.get('kind') != 'metadata':
                continue
            payload = event.get('payload')
            if isinstance(payload, dict) and isinstance(payload.get('sha256'), str):
                metadata_fingerprint = payload['sha256']
            break
    return session_id, metadata_fingerprint


def replay(session, output, *, apply_a3_reviewed_fields=False):
    candidates = set()
    # Two streaming passes avoid retaining gigabytes of legacy graph snapshots.
    with open_recorded_events(session) as source:
        for line in source:
            e = json.loads(line)
            p = e['payload']
            if e['kind'] == 'ui_text_candidate' and '<voffset=' in p['text'] and re.search(r'\b(?:used|sent out|fainted)\b', plain_text(p['text'])):
                candidates.add(p['object'])
    adapter, popup_tracker, counts = DirectObservationAdapter(), PopupEpisodeTracker(), Counter()
    session_id, metadata_fingerprint = _recording_metadata(session)
    tracker_shadow = DirectTrackerShadowAdapter(
        resolver=DirectBattleIdentityResolver(
            session_id=session_id,
            expected_metadata_fingerprint=metadata_fingerprint,
            clock_mode="replay",
        ),
        apply_a3_reviewed_fields=apply_a3_reviewed_fields,
    )
    finished = False
    journal_integrity_failed = False
    last_journal_kind = None
    successful_finish_seen = False
    post_finish_violation = False
    terminal_outcome = 'running'
    integrity_failure_reason = None
    integrity_failure_observations = []

    def remember_integrity_failure(reason):
        nonlocal integrity_failure_reason
        if not integrity_failure_observations or integrity_failure_observations[-1] != reason:
            integrity_failure_observations.append(reason)
        if integrity_failure_reason is None:
            integrity_failure_reason = reason

    with output.open('x', encoding='utf-8') as target, open_recorded_events(session) as source:
        for line in source:
            e = json.loads(line)
            adapter_failed_before = adapter.hud.failed
            adapter.consume(e)
            adapter_integrity_transition = adapter.hud.failed and not adapter_failed_before
            kind = e['kind']
            last_journal_kind = kind
            if kind == 'finished':
                finished = True
            event_integrity_reason = _event_integrity_reason(e)
            record_integrity_failure = event_integrity_reason is not None
            if event_integrity_reason is not None:
                remember_integrity_failure(event_integrity_reason)
            if adapter_integrity_transition:
                remember_integrity_failure(
                    event_integrity_reason or f'adapter_integrity:{kind}'
                )
            journal_integrity_failed |= bool(record_integrity_failure or adapter.hud.failed)
            if successful_finish_seen:
                post_finish_violation = True

            if journal_integrity_failed:
                terminal_outcome = 'integrity_lost'
            elif kind == 'finished':
                finished = True
                if successful_finish_seen:
                    terminal_outcome = 'finished_after_finish'
                elif not journal_integrity_failed:
                    successful_finish_seen = True
                    terminal_outcome = 'finished_success'
            elif kind == 'detached':
                if successful_finish_seen:
                    terminal_outcome = 'detached_after_finish'
                else:
                    terminal_outcome = 'detached_expected'
            elif kind in {'operator_stop', 'interrupted'}:
                terminal_outcome = f'{kind}_after_finish' if post_finish_violation else kind
            elif post_finish_violation and terminal_outcome == 'finished_success':
                terminal_outcome = 'record_after_finish'

            event = None
            popup_events = []
            if e['kind'] == 'popup_snapshot_candidate' and not adapter.hud.failed:
                popup_events = popup_tracker.consume(
                    e['payload'], sequence=e['sequence'], timestamp_ns=e['host_monotonic_ns'])
                counts['popup_episode_candidates'] += len(popup_events)
            if e['kind'] == 'ui_text_candidate' and not adapter.hud.failed:
                text = plain_text(e['payload']['text'])
                popup = popup_candidate(text)
                if popup:
                    event = {'text': text, 'candidate': popup, 'object': e['payload']['object'],
                             'visibility': 'unverified', 'source_selection': 'popup_text_shape'}
                    counts['event_ability_item_popup'] += 1
            if e['kind'] == 'ui_text_candidate' and e['payload']['object'] in candidates and not adapter.hud.failed:
                text = plain_text(e['payload']['text'])
                parsed = parse_direct_event(text)
                if parsed:
                    parsed = reconcile_action_restriction(
                        parsed, adapter.snapshot(e['host_monotonic_ns'])['ui'])
                    event = {'text': text, 'candidate': parsed, 'object': e['payload']['object'],
                             'visibility': 'unverified', 'source_selection': 'offline_subtitle_heuristic'}
                    counts['event_'+parsed['type']] += 1
            replay_lifecycle = kind in _REPLAY_LIFECYCLE_KINDS
            normal_packet = (
                kind in {'reference_frame', 'finished'}
                or replay_lifecycle
                or event is not None
                or bool(popup_events)
            )
            # Parser-detected corruption is an unconditional integrity
            # boundary for every journal kind, including stale lifecycle
            # records.  It must not be consumed through normal causal
            # lifecycle ordering.
            synthetic_integrity_boundary = adapter_integrity_transition
            if not normal_packet and not synthetic_integrity_boundary:
                continue
            snapshot = adapter.snapshot(e['host_monotonic_ns'])
            packet_kind = 'integrity_failed' if synthetic_integrity_boundary else kind
            packet_event = event
            if synthetic_integrity_boundary:
                packet_event = {
                    'type': 'integrity_boundary',
                    'source_journal_kind': kind,
                }
            packet = {'sequence': e['sequence'], 'host_monotonic_ns': e['host_monotonic_ns'],
                      'journal_kind': packet_kind, 'event': packet_event,
                      **snapshot}
            packet['integrity_failed'] = bool(
                snapshot['integrity_failed']
                or record_integrity_failure
                or adapter_integrity_transition
            )
            if synthetic_integrity_boundary:
                poison_reason = (
                    event_integrity_reason or f'adapter_integrity:{kind}'
                )
                packet['synthetic_integrity_boundary'] = True
                packet['source_journal_kind'] = kind
                packet['integrity_failure_reason'] = poison_reason
            # Keep the direct-reader contract beside the raw observation packet.
            # This is a private shadow tracker update only; it never reaches the
            # production ShadowLoop tracker or the action executor.
            packet['metadata_fingerprint'] = metadata_fingerprint
            if synthetic_integrity_boundary:
                contract = tracker_shadow.poison_integrity(
                    packet,
                    reason=poison_reason,
                    detail=f'adapter detected integrity loss in {kind}',
                    now_ns=e['host_monotonic_ns'],
                    clock_mode='replay',
                )
            else:
                contract = tracker_shadow.consume(
                    packet, now_ns=e['host_monotonic_ns'], clock_mode="replay")
            packet['tracker_ingest'] = contract.as_dict()
            packet['inferred_field_effects'] = tracker_shadow.last_inferred_field_effects
            ui = packet.get('ui')
            if isinstance(ui, dict):
                restriction = None
                if isinstance(packet_event, dict):
                    inner = packet_event.get('candidate')
                    restriction = inner if isinstance(inner, dict) else packet_event
                ui['legality_snapshot'] = legality_snapshot(
                    ui, restriction=restriction)
            if contract.shadow_tracker_applied:
                packet['tracker_shadow'] = tracker_shadow.comparison_snapshot()
            if tracker_shadow.apply_reviewed_native_field_effects:
                field = tracker_shadow.shadow_tracker.state.field
                packet['shadow_field'] = {
                    'weather': field.weather,
                    'terrain': field.terrain,
                    'trick_room': field.trick_room,
                    'tailwind_p1': field.tailwind_p1,
                    'tailwind_p2': field.tailwind_p2,
                }
                counts['shadow_field_sandstorm'] += int(field.weather == 'sandstorm')
                counts['shadow_field_grassyterrain'] += int(field.terrain == 'grassyterrain')
                counts['shadow_field_tailwind_p2'] += int(field.tailwind_p2 > 0)
            counts['tracker_packets'] += 1
            counts['tracker_contracts_with_identity'] += int(contract.battle_identity is not None)
            counts['tracker_complete_active_slot_packets'] += int(contract.complete_active_slots)
            counts['tracker_candidates'] += int(contract.tracker_update_candidate is not None)
            counts['tracker_shadow_applied'] += int(contract.shadow_tracker_applied)
            counts['tracker_blocked_packets'] += int(bool(contract.blockers))
            counts['tracker_transition_events'] += len(contract.transitions)
            counts['lifecycle_records_replayed'] += int(replay_lifecycle)
            counts['synthetic_integrity_boundaries'] += int(synthetic_integrity_boundary)
            if popup_events:
                packet['popup_events'] = popup_events
            if kind == 'reference_frame':
                packet['frame'] = e['payload']['file']
                packet['atomic'] = False
                packet['frame_capture_started_ns'] = e['payload']['capture_started_ns']
                packet['frame_capture_finished_ns'] = e['payload']['capture_finished_ns']
                packet['frame_pairing'] = 'observations_at_frame_receipt; may_postdate_capture_start'
            target.write(json.dumps(packet, ensure_ascii=False)+'\n')
            counts['packets'] += 1
            counts['with_ui'] += packet['ui'] is not None
            counts['with_hud'] += bool(packet['hud']['items'])
    integrity_failed = bool(journal_integrity_failed or adapter.hud.failed)
    terminal_health = (
        'integrity_lost'
        if integrity_failed
        else 'clean_shutdown'
        if successful_finish_seen
        and not post_finish_violation
        and terminal_outcome == 'finished_success'
        else 'incomplete'
    )
    return {
        'counts': dict(counts),
        'finished': finished,
        'successful_finish': successful_finish_seen,
        'integrity_failed': integrity_failed,
        'integrity_failure_reason': integrity_failure_reason,
        'integrity_failure_observations': integrity_failure_observations,
        'terminal_health': terminal_health,
        'terminal_outcome': terminal_outcome,
        'post_finish_violation': post_finish_violation,
        'last_journal_kind': last_journal_kind,
        'tracker_apply_authorized': False,
        'tracker_shadow_only': True,
        'apply_a3_reviewed_fields': apply_a3_reviewed_fields,
        'state_authority': False,
        'production_ready': False,
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--apply-a3-reviewed-fields', action='store_true')
    args = parser.parse_args()
    result = replay(
        args.session,
        args.output,
        apply_a3_reviewed_fields=args.apply_a3_reviewed_fields,
    )
    with args.output.with_suffix('.summary.json').open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result))
    raise SystemExit(int(result['integrity_failed'] or not result['finished']))
