"""Frozen, bounded design for the development-only Protect intervention."""
from collections import Counter
from pathlib import Path
import sys
from uuid import uuid4

from config.regulation import REGULATION

from . import archival_contract as archive
from .campaign_preparation import binding, fresh_output, seal
from .defensive_evidence import HISTORICAL_PROPOSAL, historical_proposal
from .defensive_tactics import LOW_HP, PROTECT_TRANSFER
from .diverse_design import contexts, runtime_fingerprint
from .provenance import digest, file_hash, write_json
from .restricted_capability import ROOT, require
from .session_checkpoint import source_guard
from .tactical_protocol import opponent_rows

HOST_PACKAGE = 'tmp/selfplay-p3bu-review-package-02/run-manifest.json'
HOST_SHA = '14c74d6ae8e30499ce7b9238688c16b0c6cc0ae72dc6af1b7efdee5f137b8f4c'
TEACHER_DATA_SHA = '3c4b202f4a175c7d98dc2d43e3b35d3bf374c8e8c4feb943c815273be2d1e26b'
CLI = ROOT / 'scripts/selfplay_defensive_pilot.py'
ARMS = ('continuation', 'standard', 'protect')
ENDPOINTS = ('parent', 'standard-fit', 'protect-fit', *ARMS)

CAPS = {'wall_seconds': 1500, 'cpu_seconds': 3600, 'rss_bytes': 8 * 2**30, 'output_bytes': 2 * 2**30}
WORKER_CAPS = CAPS | {'wall_seconds': 1320}
COLD_CAPS = CAPS | {'wall_seconds': 180, 'cpu_seconds': 360, 'output_bytes': 64 * 2**20}
GPU_RESERVED_BYTES = 4 * 2**30
GATES = {'protect_mass_lift_each_ancestry': .02,
         'protect_vs_standard_min_paired_gain': .05,
         'protect_vs_warm_min_paired_gain': .03,
         'minimum_paired_lower95': -.05,
         'maximum_acceptable_outer_wall_seconds': 1200}
HOST_SOURCES = (
    'src/doubles/selfplay/owned_host_v3.py', 'src/doubles/selfplay/windows_job_v3.py',
    'src/doubles/selfplay/process_ownership_v2.py', 'scripts/owned_child_bootstrap_v2.py',
)


def reviewed_host():
    path = archive.checked({'path': str(ROOT / HOST_PACKAGE), 'sha256': HOST_SHA})
    manifest = archive.envelope(path)
    sources = {name: manifest['sources'][name] for name in HOST_SOURCES}
    require(all(file_hash(ROOT / name) == sha for name, sha in sources.items()), 'Reviewed host source drift')
    return binding(path), sources


def pilot_rows(proposal):
    train = proposal['pool']['selected']['train']
    development = proposal['pool']['selected']['development']
    require(len(train) == 32 and len(development) == 8, 'Unexpected diagnostic pool size')
    schedule = {}
    for seed in proposal['design']['training_seeds']:
        base = contexts(seed, 'low-hp-protect-v1-train', train, 128)
        # Each training family appears twice, across both sides and modes.
        selected = [row for i, row in enumerate(base) if i//32 in ((0, 3) if i % 2 == 0 else (1, 2))]
        role_counts = Counter((row['mode'], row['learner_side']) for row in selected)
        require(len(role_counts) == 4 and set(role_counts.values()) == {16}, 'Unbalanced pilot collection')
        # Fixed opponent weights as well as matched constructor and policy RNG streams.
        opponents = ('heuristic', 'heuristic', 'predecessor', 'prior-0', 'prior-1', 'prior-2', 'heuristic', 'heuristic')
        selected.sort(key=lambda row: digest(['low-hp-protect-v1-opponent', row['context_id']]))
        train_rows = [dict(row, opponent=opponents[i % len(opponents)]) for i, row in enumerate(selected)]
        eval_rows = opponent_rows(contexts(seed, 'low-hp-protect-v1-development', development, 32), 'heuristic')
        controls = opponent_rows(contexts(seed, 'low-hp-protect-v1-parity', development, 32)[::8], 'heuristic')
        schedule[str(seed)] = {'train': train_rows, 'development': eval_rows, 'parity': controls}
    all_rows = [row for splits in schedule.values() for rows in splits.values() for row in rows]
    require(len({row['context_id'] for row in all_rows}) == len({tuple(r['seed']) for r in all_rows}) == len(all_rows),
            'Pilot schedule streams overlap')
    return schedule


def prepare(out, diagnosis):
    from .defensive_parity import fixture_pin

    proposal = historical_proposal()
    require(proposal['format_id'] == REGULATION.doubles_format, 'Published format differs from CURRENT_REGULATION')
    diagnosis = Path(diagnosis).resolve()
    evidence = archive.manifest(diagnosis)
    require(evidence['schema'] == 'defensive-tactics-diagnosis-v1'
            and evidence['proposal'] == binding(ROOT / HISTORICAL_PROPOSAL)
            and evidence['signal_source'] == binding(ROOT / 'src/doubles/selfplay/defensive_tactics.py')
            and evidence['source'] == binding(ROOT / 'src/doubles/selfplay/defensive_evidence.py')
            and evidence['ancestries'] == proposal['design']['training_seeds'], 'Diagnosis/signal mismatch')
    summary = archive.strict_json(diagnosis.parent / 'summary.json')
    require(all(row['branch_counts'].get('gain', 0) > row['branch_counts'].get('regression', 0)
                for row in summary), 'Replay evidence does not support the Protect pilot')
    host, host_sources = reviewed_host()
    new_sources = [CLI, *Path(__file__).parent.glob('defensive_*.py')]
    sources = proposal['sources'] | host_sources | {
        path.relative_to(ROOT).as_posix(): file_hash(path) for path in new_sources}
    require(all(sources[name] == sha for name, sha in proposal['sources'].items()), 'Frozen historical source changed')
    data = archive.checked(proposal['dataset'])
    require(file_hash(data) == TEACHER_DATA_SHA, 'Unexpected training-only label dataset')
    out = fresh_output(Path(out))
    out.mkdir()
    basis = out / 'basis'
    basis.mkdir()
    write_json(basis / 'schedule.json', pilot_rows(proposal))
    return seal(basis, {
        'schema': 'defensive-development-pilot-plan-v1', 'identity': uuid4().hex, 'run_root': str(out),
        'format_id': REGULATION.doubles_format, 'diagnosis': binding(diagnosis),
        'historical_proposal': binding(ROOT / HISTORICAL_PROPOSAL), 'teacher_data': binding(data),
        'reviewed_host': host, 'correction_fixture': fixture_pin(),
        'sources': sources, 'source_digest': digest(sources), 'runtime': runtime_fingerprint(proposal['design']),
        'parent_checkpoints': proposal['parent_checkpoints'], 'training_seeds': proposal['design']['training_seeds'],
        'arms': list(ARMS), 'endpoints': list(ENDPOINTS), 'teacher_steps_per_fit': 64,
        'maximum_ppo_steps_per_arm': 2, 'games_per_arm': 64, 'development_games_per_endpoint': 32,
        'protect_signal': {'max_hp_fraction': LOW_HP, 'teacher_mass_transfer': PROTECT_TRANSFER},
        'expected_behavior': 'Eligible fresh Protect mass rises for both treatment endpoints in each ancestry.',
        'go_gates': GATES, 'outer_caps': CAPS, 'worker_caps': WORKER_CAPS, 'cold_caps': COLD_CAPS,
        'gpu_reserved_bytes': GPU_RESERVED_BYTES, 'maximum_concurrent_cuda_workers': 2,
        'campaign_credit': 0, 'final_family_evaluation': False, 'long_run_launch_approved': False,
    })


def load_plan(path, sha):
    path = archive.checked({'path': str(Path(path).resolve()), 'sha256': sha})
    plan = archive.manifest(path)
    root = Path(plan['run_root'])
    require(root.is_relative_to(ROOT / 'tmp') and path == root / 'basis/run-manifest.json'
            and plan['schema'] == 'defensive-development-pilot-plan-v1'
            and plan['format_id'] == REGULATION.doubles_format
            and plan['final_family_evaluation'] is False and plan['long_run_launch_approved'] is False
            and plan['campaign_credit'] == 0 and plan['outer_caps'] == CAPS and plan['worker_caps'] == WORKER_CAPS
            and plan['cold_caps'] == COLD_CAPS and plan['go_gates'] == GATES
            and plan['gpu_reserved_bytes'] == GPU_RESERVED_BYTES
            and plan['reviewed_host'] == reviewed_host()[0], 'Bounded experiment identity or limits drifted')
    source_guard(plan)
    return plan, root


def command(stage, path, sha):
    return [sys.executable, '-u', str(CLI), stage, '--plan', str(path), '--sha256', sha]
