"""Build the MIT Engaging bundle for Regulation M-D Singles tranche 4 (8,388,608-game scale-up).

Tranche 4 is tranche 2's recipe on training roster v2 at 8x the budget (32,768 rounds x 256 games).
The cosine LR and linear entropy schedules span ``ppo_rounds``, so they stretch with the budget, as
tranche 1 stretched the pilot. Configs exist for both preview heads and two seeds; the head is chosen
at launch from the tranche-3 verdict (ADOPT -> matchup, otherwise additive). Its evaluation protocol
(``config/selfplay/md_singles_tranche4_scale_eval_protocol_v1.json``) is frozen before training and is
run locally on the pinned Showdown engine after copy-back.

    python scripts/selfplay_md_singles_engaging_package.py --out tmp/singles-engaging-bundle-01

Produces ``<out>/singles_md_engaging_t4.tar.gz`` (code closure of ``scripts/selfplay_singles_train.py``,
roster v2, configs, Slurm script, ``verify_singles_cluster_env.py``, runbook, checksums) and
``<out>/bundle_manifest.json``.
"""
from __future__ import annotations

import argparse
import json
import py_compile
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION  # noqa: E402
from scripts.selfplay_md_engaging_package_v3 import SETUP_ENGAGING_SH, build_tarball, write_text_lf  # noqa: E402
from src.doubles.selfplay.common import binding, fresh_output, require  # noqa: E402
from src.doubles.selfplay.provenance import file_hash, write_json  # noqa: E402
from src.doubles.selfplay.validation_sources import import_closure  # noqa: E402

TRAIN_ROOTS = ('scripts/selfplay_singles_train.py',)
DATA_DIR = ROOT / 'data' / REGULATION.slug
ROSTER = DATA_DIR / 'md_singles_train_roster_v2.json'
RECIPE = ROOT / 'config/selfplay/md_singles_tranche2_roster_v2.json'
TOP = 'singles_md_engaging_t4'
ROUNDS = 32768
GAMES_PER_ROUND = 256
SEEDS = {'seed0': 2026120810, 'seed1': 2026120820}
HEADS = ('additive', 'matchup')


def tranche_configs() -> dict[str, dict]:
    """Tranche 2's recipe (roster v2) at 8x budget, one config per preview head and seed."""
    base = {k: v for k, v in json.loads(RECIPE.read_text(encoding='utf-8')).items() if not k.startswith('_')}
    base.update(roster_path='data/roster_singles_md.json', ppo_rounds=ROUNDS, games_per_round=GAMES_PER_ROUND,
                eval_checkpoint_every=2048, checkpoint_every=64)
    out = {}
    for head in HEADS:
        for tag, seed in SEEDS.items():
            out[f'configs/md_singles_tranche4_8m_{head}_{tag}.json'] = {
                '_comment': (f'Singles tranche 4: tranche 2 recipe (config/selfplay/md_singles_tranche2_roster_v2.json) '
                             f'on roster v2 at 8x budget ({ROUNDS} rounds x {GAMES_PER_ROUND} = '
                             f'{ROUNDS * GAMES_PER_ROUND:,} games), preview_head {head}, {tag}. Judged by '
                             'config/selfplay/md_singles_tranche4_scale_eval_protocol_v1.json.'),
                **base, 'seed': seed, 'preview_head': head,
            }
    out['configs/singles_smoke.json'] = {**base, 'seed': 2026120801, 'ppo_rounds': 2, 'games_per_round': 64,
                                         'threads': 4, 'checkpoint_every': 1, 'eval_checkpoint_every': 1,
                                         'critic_warmup_rounds': 1}
    return out


SBATCH = """#!/usr/bin/env bash
#SBATCH --job-name=pkmn-singles-t4
#SBATCH --partition=ou_bcs_normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --signal=B:TERM@240
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$ROOT"
mkdir -p logs runs

# Pick the head from the tranche-3 verdict: ADOPT -> matchup, NON_INFERIOR/REJECT -> additive.
CONFIG="${CONFIG:?set CONFIG=configs/md_singles_tranche4_8m_<additive|matchup>_<seed0|seed1>.json}"
RUN_NAME="${RUN_NAME:-$(basename "$CONFIG" .json)}"
OUT_DIR="runs/${RUN_NAME}"
RESUME_JSON="${OUT_DIR}/latest/resume.json"

# shellcheck disable=SC1091
source "$ROOT/.venv/bin/activate"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "[sbatch] host=$(hostname) job=${SLURM_JOB_ID:-local} run=${RUN_NAME} config=${CONFIG}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

if [[ -f "$RESUME_JSON" ]]; then
  echo "[sbatch] Resuming from existing checkpoint: $RESUME_JSON"
  TRAIN_ARGS=(--resume-from "$RESUME_JSON" --out "$OUT_DIR")
else
  echo "[sbatch] Starting Singles tranche 4 from scratch"
  TRAIN_ARGS=(--config "$CONFIG" --out "$OUT_DIR")
fi

# --signal=B:TERM@240 reaches only this shell. Forward it so the trainer checkpoints and exits as
# signal_stopped, then requeue: Slurm never requeues a job that hits its time limit by itself.
python -u scripts/selfplay_singles_train.py "${TRAIN_ARGS[@]}" &
TRAIN_PID=$!
trap 'echo "[sbatch] SIGTERM: asking trainer ${TRAIN_PID} to checkpoint and stop"; kill -TERM "${TRAIN_PID}" 2>/dev/null || true' TERM
set +e
wait "${TRAIN_PID}"
while kill -0 "${TRAIN_PID}" 2>/dev/null; do wait "${TRAIN_PID}"; done
set -e

STATUS="$(python -c "import json; print(json.load(open('${OUT_DIR}/summary.json'))['status'])")"
echo "[sbatch] Run status: ${STATUS}"
if [[ "$STATUS" == "wall_stopped" || "$STATUS" == "signal_stopped" ]]; then
  if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    echo "[sbatch] Requeuing unfinished Slurm job ${SLURM_JOB_ID}..."
    scontrol requeue "${SLURM_JOB_ID}"
  fi
fi
"""


VERIFY_PY = '''"""Verify the Singles tranche-4 bundle: checksums, pikapro, roster, cold restart for both heads, throughput."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION  # noqa: E402
from src.doubles.selfplay.common import require  # noqa: E402
from src.doubles.selfplay.pikapro_env import load_pikapro  # noqa: E402
from src.doubles.selfplay.provenance import file_hash  # noqa: E402

TRAIN = 'scripts/selfplay_singles_train.py'


def run(cmd):
    proc = subprocess.run([sys.executable, '-u', *cmd], cwd=ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f'Command failed: {cmd}' + chr(10) + proc.stdout[-3000:] + chr(10) + proc.stderr[-3000:])


def main() -> int:
    t0 = time.time()
    manifest = json.loads((ROOT / 'CHECKSUMS.json').read_text(encoding='utf-8'))
    for rel, expected in manifest.items():
        require((ROOT / rel).is_file(), f'Missing packaged file: {rel}')
        require(file_hash(ROOT / rel) == expected, f'Checksum mismatch on {rel}')
    pk = load_pikapro()
    require(pk.__version__ == '0.3.0', f'pikapro {pk.__version__} != 0.3.0')
    roster = json.loads((ROOT / 'data/roster_singles_md.json').read_text(encoding='utf-8'))
    bad = [(i, pk.validate(p, REGULATION.singles_format)) for i, p in enumerate(roster['packed_teams'])]
    bad = [b for b in bad if b[1]]
    require(not bad, f'pikapro rejected {len(bad)} roster teams: {bad[:3]}')
    report = {'verified_files': len(manifest), 'pikapro_version': pk.__version__,
              'cuda_available': torch.cuda.is_available(),
              'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
              'validated_roster_teams': len(roster['packed_teams']), 'cold_restart': {}}
    smoke = ROOT / 'configs/singles_smoke.json'
    with tempfile.TemporaryDirectory(prefix='singles-t4-verify-') as tmpd:
        td = Path(tmpd)
        for head in ('additive', 'matchup'):
            run([TRAIN, '--config', str(smoke), '--preview-head', head, '--out', str(td / f'{head}_ctrl')])
            run([TRAIN, '--config', str(smoke), '--preview-head', head, '--out', str(td / f'{head}_paused'),
                 '--pause-after-rounds', '1'])
            run([TRAIN, '--resume-from', str(td / f'{head}_paused/latest/resume.json'), '--out', str(td / f'{head}_resumed')])
            ctrl = json.loads((td / f'{head}_ctrl/summary.json').read_text(encoding='utf-8'))
            res = json.loads((td / f'{head}_resumed/summary.json').read_text(encoding='utf-8'))
            require(ctrl['model_sha256'] == res['model_sha256'], f'{head}: cold-restart model hash mismatch')
            require(ctrl['cursor'] == res['cursor'], f'{head}: cursor mismatch')
            require(ctrl['config']['preview_head'] == head, f'{head}: head not applied')
            report['cold_restart'][head] = {'passed': True, 'model_sha256': ctrl['model_sha256'],
                                            'parameters': ctrl['parameters']}
        cfg = ROOT / 'configs/md_singles_tranche4_8m_additive_seed0.json'
        run([TRAIN, '--config', str(cfg), '--rounds', '8', '--out', str(td / 'throughput')])
        tp = json.loads((td / 'throughput/summary.json').read_text(encoding='utf-8'))
    games = json.loads(cfg.read_text(encoding='utf-8'))
    total = games['ppo_rounds'] * games['games_per_round']
    report['throughput_games_per_hour'] = round(tp['games_per_hour'], 1)
    report['projected_hours_for_tranche'] = round(total / max(tp['games_per_hour'], 1.0), 2)
    report['tranche_games'] = total
    report['elapsed_seconds'] = round(time.time() - t0, 1)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
'''


README = """# MIT Engaging runbook: Regulation M-D Singles tranche 4 (8,388,608 games)

Self-contained bundle for `ou_bcs_normal` (1 GPU). Training uses PyPI `pikapro==0.3.0`; no Rust build.

## What runs

Tranche 2's recipe (width 128, learned bring-3 preview, carryover sampling 0.50, critic warm-up 4) on
training roster v2 (`data/roster_singles_md.json`, @@ROSTER_TEAMS@@ teams in @@ROSTER_FAMILIES@@ families),
trained from scratch at 8x the budget: 32,768 rounds x 256 games. The LR (cosine) and entropy (linear)
schedules span all rounds. Milestone weights every 2,048 rounds; resume checkpoints every 64.

Configs (`configs/`): `md_singles_tranche4_8m_<head>_<seed>.json` for head `additive` or `matchup` and
`seed0` (2026120810) or `seed1` (2026120820). **Choose the head from the tranche-3 verdict that the local
evaluation reports (ADOPT -> matchup, NON_INFERIOR or REJECT -> additive).** Run seed0 first; seed1 is the
replication and can run at the same time on a second GPU.

## Steps

1. `tar -xzf singles_md_engaging_t4.tar.gz && cd singles_md_engaging_t4`
2. `module load python/3.11` if needed, then `bash scripts/setup_engaging_env.sh`
3. Gate (about 2-4 min on a GPU node, e.g. inside `srun --gres=gpu:1 --cpus-per-task=10 --pty bash`):
   `source .venv/bin/activate && python -u scripts/verify_singles_cluster_env.py`
   Expect `validated_roster_teams: @@ROSTER_TEAMS@@`, cold restart passed for both heads, and a
   `projected_hours_for_tranche`.
4. Launch: `CONFIG=configs/md_singles_tranche4_8m_<head>_seed0.json sbatch slurm/train_singles_md.sbatch`
   (optionally the same with `_seed1`). The job checkpoints on the 12 h limit's warning signal and requeues
   itself until `runs/<run>/summary.json` says `complete`.
5. Copy back `runs/<run>/{final.pt,summary.json,metrics.jsonl,checkpoints/}` and `logs/pkmn-singles-t4-*.out` into
   `build/singles_tranche4_8m_seed0/` (seed1: `build/singles_tranche4_8m_seed1/`) on the local machine.

## After copy-back (local, pinned Showdown)

    python scripts/monitor_singles_checkpoints.py --run build/singles_tranche4_8m_seed0 --out build/singles_tranche4_monitor.json
    python scripts/eval_singles_native_pilot.py --protocol config/selfplay/md_singles_tranche4_scale_eval_protocol_v1.json --out build/singles_tranche4_eval_v1
"""


def run(out: Path) -> Path:
    for req in (ROSTER, RECIPE):
        require(req.is_file(), f'Required input missing: {req}')
    out = fresh_output(out)
    stage = out / TOP
    stage.mkdir(parents=True)

    files = sorted(import_closure(ROOT, TRAIN_ROOTS))
    for rel in files:
        (stage / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, stage / rel)
    for pkg in ('src/__init__.py', 'config/__init__.py', 'scripts/__init__.py'):
        if (ROOT / pkg).is_file() and not (stage / pkg).is_file():
            (stage / pkg).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / pkg, stage / pkg)
    for rel in files:
        py_compile.compile(str(stage / rel), doraise=True)

    (stage / 'data').mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROSTER, stage / 'data/roster_singles_md.json')
    for rel, payload in tranche_configs().items():
        write_json(stage / rel, payload)
    write_text_lf(stage / 'requirements-linux.txt',
                  'pikapro==0.3.0\nnumpy>=1.26,<3\nscipy>=1.13\npsutil>=5.9\ntorch>=2.4\ncertifi\npytest\n')
    write_text_lf(stage / 'scripts/setup_engaging_env.sh',
                  SETUP_ENGAGING_SH.replace('scripts/verify_md_cluster_env.py', 'scripts/verify_singles_cluster_env.py'))
    write_text_lf(stage / 'scripts/verify_singles_cluster_env.py', VERIFY_PY)
    py_compile.compile(str(stage / 'scripts/verify_singles_cluster_env.py'), doraise=True)
    write_text_lf(stage / 'slurm/train_singles_md.sbatch', SBATCH)
    roster = json.loads(ROSTER.read_text(encoding='utf-8'))
    readme = README.replace('@@ROSTER_TEAMS@@', str(len(roster['packed_teams']))).replace(
        '@@ROSTER_FAMILIES@@', str(roster.get('families', len(roster['packed_teams']))))
    write_text_lf(stage / 'CLUSTER_AGENT_README.md', readme)

    checksums = {p.relative_to(stage).as_posix(): file_hash(p) for p in sorted(stage.rglob('*'))
                 if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc'}
    write_json(stage / 'CHECKSUMS.json', checksums)
    tar_path = out / f'{TOP}.tar.gz'
    build_tarball(stage, tar_path, TOP)
    manifest = {
        'schema': 'engaging-singles-bundle-v1',
        'regulation': REGULATION.code,
        'bundle_tarball': str(tar_path),
        'bundle_sha256': file_hash(tar_path),
        'bundle_size_mb': round(tar_path.stat().st_size / (1024 * 1024), 2),
        'files_packaged': len(checksums),
        'python_closure_files': len(files),
        'roster': binding(ROSTER),
        'recipe_parent': binding(RECIPE),
        'tranche_games': ROUNDS * GAMES_PER_ROUND,
        'configs': {rel: file_hash(stage / rel) for rel in sorted(checksums) if rel.startswith('configs/')},
    }
    write_json(out / 'bundle_manifest.json', manifest)
    print(f"BUILT {tar_path} ({manifest['bundle_size_mb']} MB, {len(checksums)} files, sha256={manifest['bundle_sha256']})",
          flush=True)
    return tar_path


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out', type=Path, default=ROOT / 'tmp/singles-engaging-bundle-01',
                    help='New output directory (must not exist)')
    run(ap.parse_args().out.resolve())
