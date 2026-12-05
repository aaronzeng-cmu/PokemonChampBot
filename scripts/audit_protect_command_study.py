"""Recompute P3BX labels from the owned artifacts and verify terminal receipts."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
import statistics
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.doubles.selfplay import archival_contract as archive
from src.doubles.selfplay.campaign_preparation import binding, fresh_output, seal
from src.doubles.selfplay.diverse_host import storage_bytes
from src.doubles.selfplay.experiment_storage import checked_index
from src.doubles.selfplay.protect_command_labels import experiment_rows, label_case, receipt_key, summarize
from src.doubles.selfplay.provenance import write_json
from src.doubles.selfplay.restricted_capability import require
from src.doubles.selfplay.smoke_ppo import state_hash


def artifact(root, manifest, name):
    pin = manifest['artifacts'][name]
    require(Path(pin['path']) == root/name, 'Artifact path escaped its sealed directory')
    return archive.checked(pin)


def capture(root):
    path = root/'capture/command.json'
    command = archive.strict_json(path)
    journal = archive.strict_json(root/'capture/resources.json')
    require(command['normal_completion'] is True and command['exit_code'] == 0
            and command['job_accounting']['active_processes'] == 0 and command['power_released']
            and not command['forced_cleanup'] and not command['unknown_processes']
            and not command['required_inspection_errors'] and not command['resource_violation']
            and all(s['accounting_complete'] for s in journal['samples'])
            and command['final_output_bytes_including_command'] == storage_bytes([root])
                == command['storage_before_command_bytes']+path.stat().st_size, 'Incomplete v3 closure')
    return {'wall_seconds': command['seconds'], 'cpu_seconds': command['job_accounting']['cpu_seconds'],
            'peak_sampled_rss': max(s['sampled_tree_rss'] for s in journal['samples']),
            'terminal_storage': command['final_output_bytes_including_command'], 'receipt': binding(path)}


def block(root, manifest, name, rows):
    events = archive.strict_json(artifact(root, manifest, f'{name}/branches.json'))
    index = checked_index(root/name/'games', rows)
    for row, event, record in zip(rows, events, index, strict=True):
        pin = manifest['artifacts'][f'{name}/games/{record["file"]}']
        require(pin['sha256'] == record['storage']['sha256']
                and event['branch_case'] == row['branch_case'] and receipt_key(event) == receipt_key(row)
                and event['semantic_sha256'] == record['semantic_sha256']
                and event['reward'] == record['rewards'][row['learner_side']]
                and event['boundaries'] == record['boundaries'], 'Branch receipt or raw-game index drift')
    return events


def coverage(labels, receipts):
    summary = {}
    for split, estimator in [('train', 'single'), ('train', 'averaged'), ('validation', 'reference')]:
        stats = {}
        for status in ('favorable', 'costly', 'small_or_tied', 'conflict'):
            rows = [r for r in labels if r['partition'] == split and r['labels'][estimator]['status'] == status]
            family = Counter(r['families'][r['learner_side']] for r in rows)
            stats[status] = {'episodes': len(rows), 'owned_families': len(family),
                'effective_owned_families': None if not rows else len(rows)**2/sum(n*n for n in family.values()),
                'source_ancestries': dict(Counter(r['seed'] for r in rows))}
        summary[split+'_'+estimator] = stats
    sensitivity = []
    for c in labels:
        if c['partition'] != 'validation':
            continue
        groups = defaultdict(list)
        events = receipts[c['case_id']]
        for panel, half, slot, opp, arm in events:
            if panel == 'reference' and arm == 'attack':
                a, b = [events[panel, half, slot, opp, x]['reward'] for x in ('attack','guard')]
                groups[opp].append((b-a)/2)
        values = [statistics.mean(groups[i]) for i in range(len(c['commands']))]
        sensitivity.append({'case': c['case_id'], 'per_command_terminal_delta': values,
                            'range': max(values)-min(values),
                            'opposing_signs': min(values) < 0 < max(values)})
    return summary, sensitivity


def active_optimizer(path):
    release = archive.manifest(path)
    state = torch.load(archive.checked(release['artifacts']['state.pt']), map_location='cpu', weights_only=True)
    require(state_hash(state) == release['state_sha256'], 'Optimizer/checkpoint bytes drifted')
    return state_hash(state['optimizer']), state_hash(state['rng']), state['cursor']['steps']


def verify_fit(root, manifest, label_path):
    plan = archive.manifest(archive.checked(manifest['plan']))
    require(plan['label_result'] == binding(label_path), 'Fit source mismatch')
    results = root/'results'
    summary = archive.strict_json(artifact(results, manifest, 'summary.json'))
    checks = []
    if not summary['fit_executed']:
        require(not summary['fits'] and manifest['supervised_optimizer_steps'] == 0, 'Unaccounted fit artifacts')
        return summary, checks
    for seed, parent in zip(sorted(summary['fits']), plan['parent_checkpoints'], strict=True):
        initial = active_optimizer(archive.checked(parent['checkpoint']))
        for arm in plan['design']['matched_arms']:
            saved = artifact(results, manifest, f'{seed}/{arm}/run-manifest.json')
            require(active_optimizer(saved) == initial, 'Supervision changed inherited PPO optimizer or RNG')
            checks.append(binding(saved))
    return summary, checks


def audit(label_root, fit_root, out):
    out = fresh_output(out)
    label_path = label_root/'results/run-manifest.json'
    result = archive.manifest(label_path)
    plan = archive.manifest(archive.checked(result['plan']))
    cases = archive.strict_json(archive.checked(plan['artifacts']['cases.json']))
    receipts = defaultdict(dict)
    games, parity, measurement = 0, 0, []
    for seed in sorted({c['seed'] for c in cases}):
        rows = experiment_rows([r for r in cases if r['seed'] == seed])
        for i in range(0, len(rows), 32):
            name = f'{seed}-{i:05d}'
            found = block(label_path.parent, result, name, rows[i:i+32])
            for r in found:
                prior = receipts[r['branch_case']]
                require(receipt_key(r) not in prior, 'Repeated branch')
                prior[receipt_key(r)] = r
            games += len(found)
            measurement.append(archive.strict_json(artifact(label_path.parent, result, name+'/measurement.json')))
        controls = block(label_path.parent, result, f'{seed}-raw-parity', rows[:2])
        require(all(r == receipts[r['branch_case']][receipt_key(r)] for r in controls), 'Raw/cached branch mismatch')
        parity += len(controls)
    rebuilt = [label_case(c, receipts[c['case_id']]) for c in cases]
    recorded = archive.strict_json(artifact(label_path.parent, result, 'labels.json'))
    historical = archive.envelope(archive.checked(plan['p3bw_branches']))
    old = archive.strict_json(archive.checked(historical['artifacts']['paired.json']))
    statistics_record = archive.strict_json(artifact(label_path.parent, result, 'statistics.json'))
    summary = summarize(rebuilt, old)
    # JSON stringifies integer count keys. Reconcile the numerical statistics and exact labels separately.
    import json
    require(json.loads(json.dumps(summary, allow_nan=False)) == statistics_record
            and rebuilt == recorded and games == result['complete_games'] and parity == result['raw_parity_games'],
            'Recomputed labels or statistical summaries drifted')
    fit_path = fit_root/'results/run-manifest.json'
    fit = archive.manifest(fit_path)
    fit_summary, endpoints = verify_fit(fit_root, fit, label_path)
    require(fit['decision'] == fit_summary['decision'] and result['final_family_games'] == fit['final_family_games'] == 0,
            'Result scopes differ')
    coords, changes = coverage(rebuilt, receipts)
    results = {'label_job': capture(label_root), 'fit_job': capture(fit_root),
        'fitted_optimizer_rng_checks': len(endpoints), 'phase_seconds': {
            k: sum(r[k] for r in measurement) for k in ('collection','inference_within_collection','serialization','byte_and_correction_audit')},
        'correction_replays': sum(r['correction_replays']['games'] for r in measurement),
        'effective_signed_coverage': coords,
        'varying_command_effect_at_least_25pp': sum(r['range'] >= .25 for r in changes),
        'varying_command_effect_opposing_signs': sum(r['opposing_signs'] for r in changes),
        'past_panel_games_verified': games, 'past_parity_games_verified': parity, 'decision': fit['decision']}
    out.mkdir()
    write_json(out/'measurements.json', results)
    write_json(out/'command-sensitivity.json', changes)
    return seal(out, {'schema': 'p3bx-passive-audit-v1', 'label_result': binding(label_path),
        'fit_result': binding(fit_path), 'checkpoints': endpoints, 'decision': fit['decision'],
        'source': binding(Path(__file__)), 'new_battles': 0, 'new_optimizer_steps': 0})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--labels', type=Path, required=True)
    p.add_argument('--fit', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    print(audit(a.labels.resolve(), a.fit.resolve(), a.out.resolve()), flush=True)
