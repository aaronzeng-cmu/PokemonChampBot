"""Assemble and clean-environment verify the Milestone 6 confirmed release bundle for NativeSlotPolicyV2."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION  # noqa: E402
from src.doubles.selfplay import archival_contract as archive  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output  # noqa: E402
from src.doubles.selfplay.pikapro_env import load_pikapro  # noqa: E402
from src.doubles.selfplay.provenance import file_hash, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402


REPLAY_SCRIPT = '''"""Standalone clean-environment (`python -I`) replay verification for the Milestone 6 release bundle."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

BUNDLE = Path(__file__).resolve().parent
MANIFEST = json.loads((BUNDLE / 'release-manifest.json').read_text(encoding='utf-8'))
REPO_ROOT = Path(MANIFEST['repo_root'])
sys.path.insert(0, str(REPO_ROOT))

import torch
from scripts.selfplay_native_teacher import settings
from scripts.selfplay_occupied_confirmation import add_final_scope
from scripts.selfplay_slot_v2_confirmation import final_panel
from scripts.selfplay_slot_v2_reference_bench import behavior_version, play_slot_v2
from src.doubles.selfplay import archival_contract as archive, experiment_storage as storage, fast_path
from src.doubles.selfplay.native_slot_policy import SlotObservation
from src.doubles.selfplay.native_slot_policy_v2 import NativeSlotPolicyV2
from src.doubles.selfplay.pikapro_env import FORMAT, load_pikapro
from src.doubles.selfplay.provenance import file_hash, write_json
from src.doubles.selfplay.restricted_capability import require


def main():
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    fast_path.enable()
    cfg = json.loads((BUNDLE / 'inference_config.json').read_text(encoding='utf-8'))
    fixture = json.loads((BUNDLE / 'saved_fixture.json').read_text(encoding='utf-8'))
    ckpt = BUNDLE / 'final.pt'
    require(file_hash(ckpt) == MANIFEST['checkpoint']['sha256'], 'Release checkpoint SHA-256 mismatch')

    pk = load_pikapro()
    from pikapro.rl import VecEnv, action_table

    parent, dex, corpora, work, pin = settings()
    plan = archive.strict_json(archive.checked(MANIFEST['confirmation_plan']))
    prospective = archive.strict_json(archive.checked(plan['inputs']['prospective']))
    prospective_plan = archive.strict_json(archive.checked(prospective['plan']))
    final, teams = final_panel(archive.checked(plan['inputs']['exposure']), work, prospective_plan)
    work = add_final_scope(work, final, teams)
    corpora = corpora | {'final': final}

    corpus_train = json.loads((REPO_ROOT / 'tmp/selfplay-p1b-build-05/corpus-train.json').read_text(encoding='utf-8'))['teams']
    probe = VecEnv(FORMAT, n=1, teams=((corpus_train[0]['packed_team'], corpus_train[1]['packed_team']),),
                   threads=1, masks='joint', opponent='external')
    layout = SlotObservation.from_columns(probe.observation['columns'])
    slot_size = pk.ActionSpace(FORMAT).slot_size
    del probe

    model = NativeSlotPolicyV2(layout, action_table(FORMAT), slot_size,
                               width=cfg['width'], cond_dim=cfg['cond_dim']).to(cfg['device']).eval()
    loaded = torch.load(ckpt, weights_only=True, map_location='cpu')
    model.load_state_dict(loaded['model'], strict=True)
    require(behavior_version(model) == cfg['policy_version'], 'Release policy version mismatch')

    out = BUNDLE / 'clean-replay-check'
    if out.exists():
        import shutil
        shutil.rmtree(out)
    out.mkdir(parents=True)
    rows = fixture['rows']
    play_slot_v2(out / 'run', rows, work, pin, corpora, dex, fixture['opponent'], float('inf'),
                 pk=pk, model=model, layout=layout, purpose='final')
    restored = storage.checked_index(out / 'run/games', rows)
    checked = []
    for rec, expected in zip(restored, fixture['expected'], strict=True):
        require(rec['id'] == expected['id']
                and rec['semantic_sha256'] == expected['semantic_sha256']
                and rec['rewards'] == expected['rewards']
                and rec['boundaries'] == expected['boundaries']
                and rec['actor_decisions'] == expected['actor_decisions'],
                f'Clean replay mismatch on game {rec["id"]}')
        checked.append({'id': rec['id'], 'semantic_sha256': rec['semantic_sha256'],
                        'rewards': rec['rewards'], 'actor_decisions': rec['actor_decisions']})
    report = out / 'clean-replay-report.json'
    write_json(report, {'passed': True, 'isolated_mode': bool(sys.flags.isolated), 'games': checked})
    print('CLEAN REPLAY PASS:', json.dumps({'isolated': bool(sys.flags.isolated), 'games': len(checked)}))


if __name__ == '__main__':
    main()
'''


def build(out: Path, confirm_dir: Path, audit_path: Path) -> Path:
    audit = archive.strict_json(audit_path)
    report = archive.strict_json(confirm_dir / 'report.json')
    plan = archive.strict_json(archive.checked(report['plan']))
    require(audit['confirmed'] is True and report['confirmed'] is True
            and audit['audited_games'] == 13200 and audit['replayed_games'] == 18,
            'Milestone 6 confirmation and full audit must pass before assembling release bundle')

    out = fresh_output(out)
    out.mkdir(parents=True)

    src_ckpt = archive.checked(plan['artifact']['checkpoint'])
    dst_ckpt = out / 'final.pt'
    shutil.copy2(src_ckpt, dst_ckpt)
    require(file_hash(dst_ckpt) == plan['artifact']['checkpoint']['sha256'], 'Copied checkpoint hash mismatch')

    pk = load_pikapro()
    node_ver = subprocess.run(['node', '--version'], capture_output=True, text=True, check=True).stdout.strip()
    inference_config = {
        'schema': 'slot-v2-inference-config-v1',
        'architecture': 'NativeSlotPolicyV2',
        'width': 128,
        'cond_dim': 32,
        'regulation': REGULATION.doubles_format,
        'device': plan['artifact']['device'],
        'search': False,
        'sampling_law': 'native-player-mask-required-switch-v2',
        'policy_version': plan['artifact']['policy'],
        'model_sha256': plan['artifact']['model_sha256'],
    }
    write_json(out / 'inference_config.json', inference_config)

    # Save a 2-battle (1 CTS + 1 OTS) confirmed final-panel fixture for clean-environment replay.
    seed = str(plan['design']['ancestries'][0])
    rows = plan['rows']['heuristic'][seed]
    sample_rows = [next(r for r in rows if r['mode'] == mode) for mode in ('cts', 'ots')]
    index_records = json.loads((confirm_dir / 'heuristic' / seed / 'slot_v2' / 'games' / 'games.json').read_text(encoding='utf-8'))
    by_id = {rec['id']: rec for rec in index_records}
    expected = [
        {k: by_id[r['id']][k] for k in ('id', 'semantic_sha256', 'rewards', 'boundaries', 'actor_decisions')}
        for r in sample_rows
    ]
    write_json(out / 'saved_fixture.json', {'opponent': 'heuristic', 'ancestry': seed, 'rows': sample_rows, 'expected': expected})

    replay_py = out / 'replay_fixture.py'
    replay_py.write_text(REPLAY_SCRIPT, encoding='utf-8')

    manifest = {
        'schema': 'm6-confirmed-release-v1',
        'date': '2026-11-29',
        'repo_root': str(ROOT.resolve()),
        'regulation': REGULATION.doubles_format,
        'team_protocol': 'Showdown 6-member packed VGC doubles team; CTS and OTS supported via player-only protocol channel',
        'checkpoint': binding(dst_ckpt),
        'inference_config': binding(out / 'inference_config.json'),
        'saved_fixture': binding(out / 'saved_fixture.json'),
        'replay_script': binding(replay_py),
        'replay_command': f'{sys.executable} -I {replay_py}',
        'confirmation_plan': report['plan'],
        'confirmation_report': binding(confirm_dir / 'report.json'),
        'confirmation_audit': binding(audit_path),
        'dependency_pins': {
            'python': platform.python_version(),
            'torch': torch.__version__,
            'cuda': torch.version.cuda,
            'numpy': np.__version__,
            'pikapro': pk.__version__,
            'node': node_ver,
            'platform': platform.platform(),
        },
        'confirmed_scores': {
            opp: {
                'slot_v2_mean': s['candidate']['mean'],
                'slot_v2_ci95': [s['candidate']['lower95'], s['candidate']['upper95']],
                'p3bs_mean': s['control']['mean'],
                'paired_gain': s['paired']['mean'],
                'paired_ci95': [s['paired']['lower95'], s['paired']['upper95']],
                'by_sheet': s['by_sheet'],
                'paired_games': s['paired_games'],
            }
            for opp, s in report['stats'].items()
        },
        'gates': report['gates'],
        'confirmed': True,
        'final_families_exposed': 55,
    }
    manifest_path = out / 'release-manifest.json'
    write_json(manifest_path, manifest)

    # Execute the standalone clean-environment (`python -I`) replay check right away.
    proc = subprocess.run([sys.executable, '-I', str(replay_py)], capture_output=True, text=True, check=True)
    print(proc.stdout.strip(), flush=True)
    return manifest_path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=ROOT / 'tmp/m6-goal-slot-v2-release-01')
    parser.add_argument('--confirm-dir', type=Path, default=ROOT / 'tmp/m6-goal-slot-v2-confirm-01')
    parser.add_argument('--audit', type=Path, default=ROOT / 'tmp/m6-goal-slot-v2-confirm-audit-01/audit.json')
    args = parser.parse_args()
    print(build(args.out, args.confirm_dir, args.audit), flush=True)
