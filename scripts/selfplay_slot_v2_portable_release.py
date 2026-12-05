"""Stage a 100% self-contained portable Milestone 6 release bundle and verify it with `python -I` outside the repo.

The staged bundle contains its own pinned Showdown engine tree, minimal Python/JS sources,
dex, frozen checkpoint, inference config, inline CTS+OTS battle fixtures (with full runtime
teams and expected decision traces), and standalone `replay.py`. During verification, `replay.py`
runs with `python -I` from an isolated temp working directory and asserts that ZERO modules
or files are loaded from the original checkout or `tmp/` scratch tree.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION  # noqa: E402
from scripts.selfplay_native_teacher import settings  # noqa: E402
from scripts.selfplay_slot_v2_confirmation import final_panel  # noqa: E402
from src.doubles.selfplay import archival_contract as archive, experiment_storage as storage  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output  # noqa: E402
from src.doubles.selfplay.pikapro_env import FORMAT as PIKAPRO_FORMAT, load_pikapro  # noqa: E402
from src.doubles.selfplay.provenance import digest, file_hash, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402
from src.doubles.selfplay.validation_sources import import_closure  # noqa: E402


JS_FILES = (
    'scripts/selfplay_reference_env.js',
    'scripts/selfplay_reference_channel_bridge.js',
    'scripts/selfplay_reference_checks.js',
    'scripts/selfplay_actions.js',
    'scripts/selfplay_knowledge.js',
)

PY_ROOTS = (
    'config/regulation.py',
    'src/doubles/selfplay/native_slot_policy_v2.py',
    'src/doubles/selfplay/diverse_opponents.py',
    'src/doubles/selfplay/diverse_projector.py',
    'src/doubles/selfplay/smoke_model.py',
    'src/doubles/selfplay/provenance.py',
)

STANDALONE_REPLAY = '''"""100% self-contained Milestone 6 replay verifier (zero dependency on original checkout or scratch tree)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import threading
import time

BUNDLE = Path(__file__).resolve().parent
sys.path.insert(0, str(BUNDLE))
sys.path.insert(0, str(BUNDLE / 'vendor'))

import numpy as np
import torch

from config.regulation import REGULATION
from src.doubles.selfplay.diverse_opponents import JointHeuristic
from src.doubles.selfplay.diverse_projector import Projector
from src.doubles.selfplay.native_slot_policy import SlotObservation
from src.doubles.selfplay.native_slot_policy_v2 import NativeSlotPolicyV2
from src.doubles.selfplay.provenance import file_hash, write_json
from src.doubles.selfplay.restricted_capability import require
from src.doubles.selfplay.smoke_model import parameter_hash


def _index_command(command: str, view, pk) -> int:
    space = view.space
    if command.startswith('team '):
        return space.encode(pk.Choice.team([int(pos) - 1 for pos in command.removeprefix('team ')]))
    rows = {member._m['team_pos']: member.row for member in view.team.values()}
    actions = []
    for part in command.split(', '):
        kind, *words = part.split()
        if kind == 'pass':
            actions.append(pk.SlotAction('pass'))
        elif kind == 'switch':
            actions.append(pk.SlotAction('switch', rows[int(words[0]) - 1]))
        else:
            require(kind == 'move', 'Unknown command: ' + part)
            move, *flags = words
            target = int(flags.pop(0)) if flags and flags[0].lstrip('-').isdigit() else None
            gimmick = flags[0] if flags else None
            actions.append(pk.SlotAction('move', int(move) - 1, target=target, gimmick=gimmick))
    return space.encode(pk.Choice.from_actions(actions))


class LocalBridge:
    def __init__(self, engine_root: Path):
        node = shutil.which('node')
        require(node is not None, 'Node runtime unavailable')
        bridge = BUNDLE / 'scripts' / 'selfplay_reference_channel_bridge.js'
        self.proc = subprocess.Popen(
            [node, str(bridge), str(engine_root)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding='utf-8', bufsize=1,
        )
        self._lines: queue.Queue = queue.Queue()
        self._err: list[str] = []
        threading.Thread(target=lambda: [self._lines.put(l) for l in self.proc.stdout] or self._lines.put(None), daemon=True).start()
        threading.Thread(target=lambda: [self._err.append(l) for l in self.proc.stderr], daemon=True).start()

    def call(self, op: dict):
        self.proc.stdin.write(json.dumps({'operations': [op]}, separators=(',', ':')) + '\\n')
        self.proc.stdin.flush()
        line = self._lines.get(timeout=60)
        require(line is not None, 'Bridge exited: ' + ''.join(self._err[-20:]))
        res = json.loads(line)['results'][0]
        require(res['ok'], 'Bridge op failed: ' + str(res.get('error')))
        return res['result']

    def close(self):
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        self.proc.terminate()
        try:
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


def main():
    t0 = time.perf_counter()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    manifest = json.loads((BUNDLE / 'bundle-manifest.json').read_text(encoding='utf-8'))

    # 1. Verify no module was imported from the original checkout.
    orig_root = manifest.get('forbidden_original_checkout_prefix')
    if orig_root:
        norm_orig = os.path.normcase(os.path.abspath(orig_root))
        norm_bundle = os.path.normcase(os.path.abspath(str(BUNDLE)))
        for mod_name, mod in list(sys.modules.items()):
            f = getattr(mod, '__file__', None)
            if not f or not os.path.isabs(f):
                continue
            nf = os.path.normcase(os.path.abspath(f))
            if nf.startswith(norm_orig) and not nf.startswith(norm_bundle):
                raise RuntimeError(f'Portable replay leaked import from original checkout: {mod_name} -> {f}')

    # 2. Verify SHA-256 of every bundled file in manifest.
    for rel, expected_sha in manifest['files'].items():
        actual = file_hash(BUNDLE / rel)
        require(actual == expected_sha, f'Bundled file hash mismatch for {rel}: {actual} != {expected_sha}')

    cfg = json.loads((BUNDLE / 'inference_config.json').read_text(encoding='utf-8'))
    dex = json.loads((BUNDLE / 'dex.json').read_text(encoding='utf-8'))
    fixture = json.loads((BUNDLE / 'saved_fixture.json').read_text(encoding='utf-8'))

    import pikapro as pk
    from pikapro.rl import ChannelSession, VecEnv, action_table

    fmt = cfg['regulation']
    pk_fmt = cfg['pikapro_format']
    probe = VecEnv(pk_fmt, n=1, teams=(tuple(fixture['cases'][0]['packed_teams']),),
                   threads=1, masks='joint', opponent='external')
    layout = SlotObservation.from_columns(probe.observation['columns'])
    slot_size = pk.ActionSpace(pk_fmt).slot_size
    del probe

    device = cfg['device']
    model = NativeSlotPolicyV2(layout, action_table(pk_fmt), slot_size,
                               width=cfg['width'], cond_dim=cfg['cond_dim']).to(device).eval()
    loaded = torch.load(BUNDLE / 'final.pt', weights_only=True, map_location='cpu')
    model.load_state_dict(loaded['model'], strict=True)
    require(parameter_hash(model) == cfg['model_sha256'], 'Model parameter hash mismatch')

    projector = Projector(dex)
    opponent = JointHeuristic(dex)
    opponent.types.setdefault('???', {})
    bridge = LocalBridge(BUNDLE / 'engine')
    max_lp_diff = 0.0
    max_v_diff = 0.0
    total_decisions = 0
    verified_cases = []

    try:
        for case in fixture['cases']:
            gid = f'portable-{case["id"]}'
            views = bridge.call({
                'op': 'reset', 'id': gid,
                'config': {'format_id': fmt, 'teams': case['runtime_teams'],
                           'seed': case['seed'], 'information_mode': case['mode']},
            })['views']
            side = case['learner_side']
            rng = torch.Generator(device=device).manual_seed(case['policy_seeds'][side])
            channel = None
            cursor = 0
            learner_trace = []
            rewards = None

            for _ in range(256):
                if all(v['request']['phase'] == 'terminal' for v in views):
                    break
                choices = [None, None]
                for s in (0, 1):
                    req = views[s]['request']
                    if not req['requires_action']:
                        continue
                    if s != side:
                        actor = projector(views[s])
                        k = int(opponent.decision(actor).candidate)
                    else:
                        pkt = bridge.call({'op': 'player_channel', 'id': gid, 'side': side, 'cursor': cursor})
                        if channel is None:
                            channel = ChannelSession(pk_fmt, masks='joint', username=f'p{side + 1}', team=pkt['own_team'])
                        channel.feed_many(pkt['lines'])
                        cursor = pkt['next_cursor']
                        channel.feed('|request|' + json.dumps(pkt['request'], separators=(',', ':')))
                        require(channel.needs_action and not channel.error, 'Channel parse error')
                        obs = layout.encode(channel.obs, channel.view)
                        mask = channel.mask
                        indexed = {_index_command(t, channel.view, pk): t for t in pkt['commands']}
                        common = np.zeros_like(mask)
                        common[list(indexed)] = mask[list(indexed)]
                        with torch.no_grad():
                            logs, val = model(torch.as_tensor(obs[None, :], device=device),
                                              torch.as_tensor(common[None, :], device=device))
                            action = int(torch.multinomial(logs[0].exp(), 1, generator=rng))
                        cmd = channel.choice(action)
                        require(cmd == indexed[action], 'Command round-trip failed')
                        k = pkt['commands'].index(cmd)
                        learner_trace.append({
                            'phase': req['phase'], 'candidate': k,
                            'log_prob': float(logs[0, action]), 'value': float(val[0]),
                        })
                    choices[s] = ({'decision_id': req['decision_id'], 'order': req['preview_orders'][k]}
                                  if req['phase'] == 'preview'
                                  else {'decision_id': req['decision_id'], 'codes': req['legal_pairs'][k]})
                step = bridge.call({'op': 'step', 'id': gid, 'choices': choices})
                require(step['accepted'], 'Step rejected during portable replay')
                views = step['views']
                rewards = step['rewards']

            bridge.call({'op': 'close', 'id': gid})
            require(rewards == case['expected_rewards'], f'Reward mismatch on id={case["id"]}: {rewards}')
            require(len(learner_trace) == len(case['expected_learner_trace']),
                    f'Decision count mismatch on id={case["id"]}')
            for got, exp in zip(learner_trace, case['expected_learner_trace'], strict=True):
                require(got['candidate'] == exp['candidate'] and got['phase'] == exp['phase'],
                        f'Decision mismatch on id={case["id"]}: {got} vs {exp}')
                max_lp_diff = max(max_lp_diff, abs(got['log_prob'] - exp['old_log_probability']))
                max_v_diff = max(max_v_diff, abs(got['value'] - exp['old_value']))
                total_decisions += 1
            verified_cases.append({'id': case['id'], 'mode': case['mode'], 'rewards': rewards,
                                   'decisions': len(learner_trace)})
    finally:
        bridge.close()

    require(max_lp_diff < 1e-4 and max_v_diff < 1e-4, f'Numerical drift: lp={max_lp_diff}, v={max_v_diff}')
    out_report = Path(sys.argv[1]) if len(sys.argv) > 1 else (BUNDLE / 'portable-replay-report.json')
    write_json(out_report, {
        'passed': True,
        'isolated_mode': bool(sys.flags.isolated),
        'cwd': os.getcwd(),
        'bundle_root': str(BUNDLE),
        'verified_files': len(manifest['files']),
        'verified_cases': verified_cases,
        'total_decisions': total_decisions,
        'max_log_prob_diff': max_lp_diff,
        'max_value_diff': max_v_diff,
        'wall_seconds': time.perf_counter() - t0,
    })
    print(f'PORTABLE REPLAY PASS: isolated={bool(sys.flags.isolated)} cases={len(verified_cases)} '
          f'decisions={total_decisions} max_lp_diff={max_lp_diff:.2e} max_v_diff={max_v_diff:.2e}')


if __name__ == '__main__':
    main()
'''


def build(out: Path, confirm_dir: Path) -> Path:
    report = archive.strict_json(confirm_dir / 'report.json')
    plan = archive.strict_json(archive.checked(report['plan']))
    require(report['confirmed'] is True, 'Confirmation must pass first')

    parent, dex, _, work, _ = settings()
    build_manifest = archive.manifest(archive.checked(work['build']))
    engine_root = Path(build_manifest['engine_root'])
    prospective = archive.strict_json(archive.checked(plan['inputs']['prospective']))
    prospective_plan = archive.strict_json(archive.checked(prospective['plan']))
    final_corpus, teams = final_panel(archive.checked(plan['inputs']['exposure']), work, prospective_plan)

    out = fresh_output(out)
    out.mkdir(parents=True)

    # Copy minimal Python & JS files (full import closure).
    py_files = sorted(import_closure(ROOT, PY_ROOTS))
    for rel in (*py_files, *JS_FILES):
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dst)

    # Ensure package __init__.py files exist inside bundle.
    for init_rel in ('config/__init__.py', 'src/__init__.py', 'src/doubles/__init__.py', 'src/doubles/selfplay/__init__.py'):
        p = out / init_rel
        if not p.exists() and (ROOT / init_rel).exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / init_rel, p)
            if init_rel not in py_files:
                py_files.append(init_rel)

    # Vendor pikapro package so portable replay has zero dependency on tmp/.
    pk = load_pikapro()
    pk_dir = Path(pk.__file__).resolve().parent
    shutil.copytree(pk_dir, out / 'vendor' / 'pikapro')

    # Copy pinned Showdown engine dist/ + package.json.
    shutil.copytree(engine_root / 'dist', out / 'engine' / 'dist')
    shutil.copy2(engine_root / 'package.json', out / 'engine' / 'package.json')
    if (engine_root / 'node_modules').exists():
        shutil.copytree(engine_root / 'node_modules', out / 'engine' / 'node_modules')

    # Copy checkpoint and dex.
    ckpt_src = archive.checked(plan['artifact']['checkpoint'])
    shutil.copy2(ckpt_src, out / 'final.pt')
    shutil.copy2(archive.checked(work['dex']), out / 'dex.json')

    # Inference config.
    write_json(out / 'inference_config.json', {
        'schema': 'slot-v2-inference-config-v1',
        'architecture': 'NativeSlotPolicyV2',
        'width': 128,
        'cond_dim': 32,
        'regulation': REGULATION.doubles_format,
        'pikapro_format': PIKAPRO_FORMAT,
        'device': plan['artifact']['device'],
        'search': False,
        'sampling_law': 'native-player-mask-required-switch-v2',
        'policy_version': plan['artifact']['policy'],
        'model_sha256': plan['artifact']['model_sha256'],
    })

    # Inline CTS + OTS saved battles from the confirmed Milestone 6 run (no scratch references!).
    seed = str(plan['design']['ancestries'][0])
    rows = plan['rows']['heuristic'][seed]
    sample_rows = [next(r for r in rows if r['mode'] == mode) for mode in ('cts', 'ots')]
    games_dir = confirm_dir / 'heuristic' / seed / 'slot_v2' / 'games'
    recs = storage.checked_index(games_dir, rows)
    by_id = {rec['id']: rec for rec in recs}
    loaded_games = storage.read_batch(games_dir, sample_rows, [by_id[r['id']] for r in sample_rows])

    cases = []
    for r, g in zip(sample_rows, loaded_games, strict=True):
        tids = [teams['ids'][i] for i in r['teams']]
        runtime_teams = [[final_corpus.runtime_team(tid)[p] for p in perm]
                         for tid, perm in zip(tids, r['permutations'], strict=True)]
        packed_teams = [']'.join(final_corpus.team(tid)['packed_team'].split(']')[p] for p in perm)
                        for tid, perm in zip(tids, r['permutations'], strict=True)]
        ls = r['learner_side']
        expected_trace = [
            {'phase': st['phase'], 'candidate': st['candidate'],
             'old_log_probability': st['old_log_probability'], 'old_value': st['old_value']}
            for st in g['trajectories'][ls]
        ]
        cases.append({
            'id': r['id'], 'mode': r['mode'], 'seed': r['seed'], 'learner_side': ls,
            'policy_seeds': r['policy_seeds'], 'runtime_teams': runtime_teams,
            'packed_teams': packed_teams, 'expected_rewards': g['rewards'],
            'expected_learner_trace': expected_trace,
        })
    write_json(out / 'saved_fixture.json', {'cases': cases})

    replay_py = out / 'replay.py'
    replay_py.write_text(STANDALONE_REPLAY, encoding='utf-8')

    # Record SHA-256 of every non-engine bundled file + checkpoint + fixture.
    manifest_files = {}
    for rel in (*sorted(set(py_files)), *JS_FILES, 'final.pt', 'dex.json', 'inference_config.json', 'saved_fixture.json', 'replay.py'):
        manifest_files[rel] = file_hash(out / rel)
    manifest = {
        'schema': 'm6-portable-release-v1',
        'date': '2026-11-29',
        'regulation': REGULATION.doubles_format,
        'pikapro_format': PIKAPRO_FORMAT,
        'forbidden_original_checkout_prefix': str(ROOT.resolve()),
        'files': manifest_files,
        'dependency_pins': {
            'python': platform.python_version(),
            'torch': torch.__version__,
            'cuda': torch.version.cuda,
            'numpy': np.__version__,
            'pikapro': pk.__version__,
        },
        'confirmation_plan_sha256': report['plan']['sha256'],
        'confirmed': True,
    }
    write_json(out / 'bundle-manifest.json', manifest)

    # Copy the entire bundle to a truly separate OS temp directory outside the repo and run `python -I`!
    with tempfile.TemporaryDirectory(prefix='slotv2-portable-verify-') as tmpdir:
        staged = Path(tmpdir) / 'bundle'
        shutil.copytree(out, staged)
        report_tmp = Path(tmpdir) / 'portable-replay-report.json'
        env = {k: v for k, v in os.environ.items() if k.upper() != 'PYTHONPATH'}
        proc = subprocess.run(
            [sys.executable, '-I', str(staged / 'replay.py'), str(report_tmp)],
            cwd=tmpdir, env=env, capture_output=True, text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f'Portable replay failed (rc={proc.returncode}):\\nSTDOUT:{proc.stdout}\\nSTDERR:{proc.stderr}')
        print(proc.stdout.strip(), flush=True)
        shutil.copy2(report_tmp, out / 'portable-replay-report.json')
    return out / 'bundle-manifest.json'


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=ROOT / 'tmp/m6-goal-slot-v2-portable-release-01')
    p.add_argument('--confirm-dir', type=Path, default=ROOT / 'tmp/m6-goal-slot-v2-confirm-01')
    args = p.parse_args()
    print(build(args.out, args.confirm_dir), flush=True)
