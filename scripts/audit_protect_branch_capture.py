"""Reconcile a completed P3BW game archive after the report-serialization failure."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.doubles.selfplay import archival_contract as archive
from src.doubles.selfplay.campaign_preparation import binding, fresh_output, seal
from src.doubles.selfplay.diverse_host import storage_bytes
from src.doubles.selfplay.experiment_storage import checked_index, read_batch
from src.doubles.selfplay.protect_branches import branch_rows, paired_results, summarize
from src.doubles.selfplay.provenance import file_hash, write_json
from src.doubles.selfplay.restricted_capability import require
from src.doubles.selfplay.tactical_corrections import validate_corrections


def check_group(path, rows):
    index = checked_index(path / 'games', rows)
    games = read_batch(path / 'games', rows, index)
    receipts = archive.strict_json(path / 'branches.json')
    corrections = 0
    for row, record, game, receipt in zip(rows, index, games, receipts, strict=True):
        require((receipt['case'], receipt['repeat'], receipt['first_action']) ==
                (row['branch_case'], row['repeat'], row['first_action'])
                and receipt['reward'] == game['rewards'][row['learner_side']]
                and receipt['semantic_sha256'] == record['semantic_sha256']
                and receipt['boundaries'] == game['boundaries'], 'Saved branch receipt drift')
        corrections += validate_corrections(game)
    return receipts, corrections


def reconcile(run, frozen, out):
    out = fresh_output(out)
    plan_path = run / 'basis/run-manifest.json'
    plan = archive.manifest(plan_path)
    old_name = 'src/doubles/selfplay/protect_branches.py'
    require(file_hash(frozen) == plan['sources'][old_name]
            and all(file_hash(ROOT / name) == sha for name, sha in plan['sources'].items() if name != old_name),
            'Original branch execution source pins drifted')
    command = run / 'capture/command.json'
    capture = archive.strict_json(command)
    resources = archive.strict_json(run / 'capture/resources.json')
    stderr = (run / 'capture/stderr.txt').read_text()
    require(capture['exit_code'] == 1 and capture['normal_completion'] is False
            and capture['power_released'] and not capture['forced_cleanup'] and not capture['resource_violation']
            and not capture['unknown_processes'] and not capture['required_inspection_errors']
            and capture['post_cleanup_job_empty_confirmed'] and capture['job_accounting']['active_processes'] == 0
            and all(r['accounting_complete'] for r in resources['samples'])
            and 'Out of range float values are not JSON compliant: nan' in stderr
            and capture['final_output_bytes_including_command'] == storage_bytes([run])
                == capture['storage_before_command_bytes'] + command.stat().st_size,
            'Archive does not match the narrowly scoped publication failure')
    cases = archive.strict_json(archive.checked(plan['artifacts']['cases.json']))
    folder = run / 'results'
    receipts, parity, corrections = defaultdict(dict), 0, 0
    for seed in sorted({r['seed'] for r in cases}):
        rows = branch_rows([r for r in cases if r['seed'] == seed])
        for start in range(0, len(rows), 32):
            recorded, n = check_group(folder / f'{seed}-{start}', rows[start:start+32])
            corrections += n
            for r in recorded:
                receipts[r['case']][r['repeat'], r['first_action']] = r
        recorded, n = check_group(folder / f'{seed}-raw-parity', rows[:2])
        corrections += n
        require(all(r == receipts[r['case']][r['repeat'], r['first_action']] for r in recorded),
                'Raw/cached parity does not reproduce')
        parity += len(recorded)
    paired = paired_results(cases, receipts)
    stored = folder / 'paired.json'
    complete = sum(len(r) for r in receipts.values())
    require(paired == archive.strict_json(stored) and len(paired) == plan['cases']
            and complete == plan['producer_games'] and parity == plan['raw_parity_games'],
            'Incomplete case or paired ledger')
    out.mkdir()
    write_json(out / 'paired.json', paired)
    write_json(out / 'statistics.json', summarize(paired))
    write_json(out / 'archive-files.json', [binding(p) for p in sorted(run.rglob('*')) if p.is_file()])
    return seal(out, {'schema': 'p3bw-protect-terminal-reconciled-v1', 'plan': binding(plan_path),
        'historical_failed_command': binding(command), 'frozen_worker_source': binding(frozen),
        'auditor': binding(Path(__file__)), 'reconciliation_statistics_source':
            binding(ROOT / old_name), 'cases': len(paired), 'producer_games': complete, 'raw_parity_games': parity,
        'recorded_request_corrections': corrections, 'new_battles': 0, 'optimizer_steps': 0,
        'training_credit': 0, 'development_games': 0, 'final_family_games': 0})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--frozen-worker', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    print(reconcile(a.run.resolve(), a.frozen_worker.resolve(), a.out.resolve()), flush=True)
