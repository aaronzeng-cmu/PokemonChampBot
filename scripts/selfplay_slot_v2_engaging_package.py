"""Verify cold-restart, measure width=128 vs width=256 throughput, and package MIT Engaging training archive."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.selfplay_native_slot_v2_broad import _reserved_all  # noqa: E402
from scripts.selfplay_native_teacher import settings  # noqa: E402
from src.doubles.selfplay import archival_contract as archive  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output  # noqa: E402
from src.doubles.selfplay.provenance import file_hash, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402
from src.doubles.selfplay.validation_sources import import_closure  # noqa: E402


TRAIN_ROOTS = (
    'scripts/selfplay_slot_v2_train.py',
    'src/doubles/selfplay/native_slot_policy_v2.py',
    'src/doubles/selfplay/pikapro_env.py',
    'src/doubles/selfplay/smoke_model.py',
    'src/doubles/selfplay/smoke_ppo.py',
    'src/doubles/selfplay/provenance.py',
    'config/regulation.py',
)

ENGAGING_SBATCH = """#!/bin/bash
#SBATCH --job-name=vgc-slotv2
#SBATCH --partition=ou_bcs_normal
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --signal=B:TERM@300
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
export CUBLAS_WORKSPACE_CONFIG=:4096:8

# Usage:
#   Pilot (1h H100):   sbatch -p ou_bcs_high --gres=gpu:h100:1 --time=01:00:00 slurm/engaging_train.sbatch configs/pilot_h100_1h.json runs/pilot_h100
#   Train (24h H100):  sbatch -p ou_bcs_normal --gres=gpu:h100:1 --time=24:00:00 slurm/engaging_train.sbatch configs/train_w256_5m.json runs/w256_5m_seed0
#   Train (24h A100):  sbatch -p ou_bcs_normal --gres=gpu:a100:1 --time=24:00:00 slurm/engaging_train.sbatch configs/train_w256_5m.json runs/w256_5m_seed0
#   Preemptible array: sbatch -p ou_bcs_low --gres=gpu:h100:1 --array=0-2 slurm/engaging_train.sbatch configs/train_w256_5m.json runs/w256_5m_arr

CONFIG="${1:?Pass config path, e.g. configs/train_w256_5m.json}"
OUT_DIR="${2:?Pass persistent output directory}"
SEED_OFFSET=0
if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
  SEED_OFFSET="${SLURM_ARRAY_TASK_ID}"
  OUT_DIR="${OUT_DIR}_seed${SLURM_ARRAY_TASK_ID}"
fi
mkdir -p logs "${OUT_DIR}"

if [ -n "${VENV_DIR:-}" ] && [ -f "${VENV_DIR}/bin/activate" ]; then
  # shellcheck disable=SC1090
  source "${VENV_DIR}/bin/activate"
elif [ -f ".venv/bin/activate" ]; then
  # shellcheck disable=SC1091
  source ".venv/bin/activate"
fi

echo "Host: $(hostname) | Job: ${SLURM_JOB_ID:-local} | Config: ${CONFIG} | Out: ${OUT_DIR} | SeedOffset: ${SEED_OFFSET}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
python3 --version
lscpu | grep -E "Model name|CPU\\(s\\):" || true

THREADS_ARG=()
if [ -n "${SLURM_CPUS_PER_TASK:-}" ]; then
  THREADS_ARG=(--threads "${SLURM_CPUS_PER_TASK}")
fi

if [ -f "${OUT_DIR}/latest/resume.json" ]; then
  echo "Resuming from ${OUT_DIR}/latest/resume.json"
  python3 -u scripts/selfplay_slot_v2_train.py --resume-from "${OUT_DIR}/latest/resume.json" --out "${OUT_DIR}"
else
  echo "Starting fresh training from ${CONFIG} (seed_offset=${SEED_OFFSET})"
  python3 -u scripts/selfplay_slot_v2_train.py --config "${CONFIG}" --out "${OUT_DIR}" --seed-offset "${SEED_OFFSET}" "${THREADS_ARG[@]}"
fi
"""

SETUP_SH = """#!/bin/bash
set -euo pipefail
export CUBLAS_WORKSPACE_CONFIG=:4096:8

# One-shot Linux environment setup for MIT Engaging (run on a login or interactive GPU node).
# If your site provides Python 3.11 via modules, load it first (e.g. `module load python/3.11` or conda).
PY_BIN="${PYTHON:-python3}"
VENV_DIR="${VENV_DIR:-.venv}"

echo "Creating venv at ${VENV_DIR} using ${PY_BIN} ($(${PY_BIN} --version))"
"${PY_BIN}" -m venv "${VENV_DIR}"
# shellcheck disable=SC1090
source "${VENV_DIR}/bin/activate"
python -m pip install --upgrade pip
python -m pip install -r requirements-linux.txt

echo "Setup complete. On a GPU node, run:"
echo "  source ${VENV_DIR}/bin/activate && python scripts/verify_cluster_env.py"
"""

VERIFY_ENV_PY = """\"\"\"Verify extracted Engaging bundle integrity, GPU/Pikapro environment, and exact pause/resume determinism.\"\"\"
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def run(args: list[str], cwd: Path):
    proc = subprocess.run(args, cwd=cwd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f'Command failed ({proc.returncode}): {args}\\nSTDOUT:\\n{proc.stdout}\\nSTDERR:\\n{proc.stderr}')
    return proc.stdout.strip()


def main():
    # 1. Verify all file checksums.
    checksums = json.loads((ROOT / 'CHECKSUMS.json').read_text(encoding='utf-8'))
    for rel, expected in checksums.items():
        actual = sha256(ROOT / rel)
        if actual != expected:
            raise RuntimeError(f'Checksum mismatch for {rel}: {actual} != {expected}')

    # 2. Probe Python, PyTorch, CUDA, and Pikapro.
    import numpy as np
    import pikapro as pk
    import torch

    info = {
        'python': platform.python_version(),
        'platform': platform.platform(),
        'cpu_count': os.cpu_count(),
        'torch': torch.__version__,
        'cuda_available': torch.cuda.is_available(),
        'cuda_version': torch.version.cuda,
        'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        'numpy': np.__version__,
        'pikapro': getattr(pk, '__version__', 'unknown'),
        'verified_files': len(checksums),
    }

    # 3. Run 2-round uninterrupted vs 1+1 cold-restart determinism check in a temp directory.
    with tempfile.TemporaryDirectory(prefix='slotv2-cluster-verify-') as tmpdir:
        tmp = Path(tmpdir)
        ctrl = tmp / 'smoke_ctrl'
        p1 = tmp / 'smoke_p1'
        p2 = tmp / 'smoke_p2'
        py = sys.executable
        run([py, '-u', str(ROOT / 'scripts/selfplay_slot_v2_train.py'),
             '--config', str(ROOT / 'configs/smoke_resume.json'), '--out', str(ctrl)], cwd=ROOT)
        run([py, '-u', str(ROOT / 'scripts/selfplay_slot_v2_train.py'),
             '--config', str(ROOT / 'configs/smoke_resume.json'), '--out', str(p1), '--pause-after-rounds', '1'], cwd=ROOT)
        run([py, '-u', str(ROOT / 'scripts/selfplay_slot_v2_train.py'),
             '--resume-from', str(p1 / 'latest/resume.json'), '--out', str(p2)], cwd=ROOT)
        c1 = json.loads((ctrl / 'summary.json').read_text(encoding='utf-8'))
        c2 = json.loads((p2 / 'summary.json').read_text(encoding='utf-8'))
        if c1['model_sha256'] != c2['model_sha256'] or c1['cursor'] != c2['cursor']:
            raise RuntimeError(f'Cold-restart mismatch: ctrl={c1["model_sha256"]} vs resumed={c2["model_sha256"]}')
        info['smoke_resume_passed'] = True
        info['smoke_model_sha256'] = c1['model_sha256']
        info['smoke_cursor'] = c1['cursor']

    print(json.dumps(info, indent=2), flush=True)


if __name__ == '__main__':
    main()
"""

AGENT_README_MD = """# NativeSlotPolicyV2 Cluster Training Package (MIT Engaging)

This archive is a self-contained training bundle for **PokemonChampBot** (`NativeSlotPolicyV2`, VGC Regulation M-C doubles, `pikapro==0.2.0` Rust simulator + PyTorch league PPO). It contains everything a cluster agent needs to verify the environment, run a 1-hour GPU pilot, launch multi-million-game training, and resume seamlessly across Slurm job limits or preemptions.

## 1. Context & Baseline
- **Confirmed baseline (Milestone 6):** `NativeSlotPolicyV2` (`width=128`, `cond_dim=32`, 356,486 params) trained for **393,216 games** (45.6 min on RTX 4080 SUPER) on this exact 921-team / 681-family pool scored **67.07%** vs original heuristic, **63.64%** vs conservative variant, and **68.94%** vs independent damage helper across 13,200 untouched final-panel Showdown games.
- **Goal of cluster training:** Scale training games (2M–10M+ games) and/or model capacity (`width=256`, `cond_dim=64`, 1,384,710 params) across independent seeds, then return `final.pt` + `summary.json` to the local workstation for Showdown evaluation.
- **Data hygiene:** `data/roster_921.json` contains **921 packed 6-mon teams across 681 families** with all reserved development and final evaluation families already excluded. Do not mix external teams into this file unless explicitly instructed.

## 2. Package Layout
- `scripts/selfplay_slot_v2_train.py` — Main resumable league-PPO trainer. Handles atomic checkpointing (`latest/resume.json`), `--resume-from`, `--seed-offset` (for Slurm arrays), `--threads`, `max_wall_seconds`, and graceful `SIGTERM` checkpointing (`--signal=B:TERM@300`).
- `scripts/verify_cluster_env.py` — Verifies `CHECKSUMS.json`, probes CUDA/PyTorch/`pikapro`, and runs a 2-round cold-restart determinism test (uninterrupted vs 1+1 pause/resume).
- `scripts/setup_engaging_env.sh` — Creates `.venv` and installs `requirements-linux.txt` (`pikapro==0.2.0`, `numpy`, `torch`).
- `slurm/engaging_train.sbatch` — Ready-to-submit Slurm wrapper (auto-activates `.venv`, auto-resumes if `${OUT_DIR}/latest/resume.json` exists, sets `--seed-offset ${SLURM_ARRAY_TASK_ID}` on arrays, supports `--requeue`).
- `data/roster_921.json` — Frozen 921-team / 681-family training pool.
- `data/imitation_warmstart.pt` — Label-smoothed imitation warm-start weights for `width=128` runs.
- `configs/`:
  - `smoke_resume.json` — 2-round (128-game) determinism verification config.
  - `pilot_h100_1h.json` — 1-hour `width=256` H100/A100 throughput pilot (512 rounds = 131,072 games, `max_wall_seconds=3300`).
  - `train_w128_2m.json` — `width=128` (356k params, imitation warm-start), 8,192 rounds = **2,097,152 games**.
  - `train_w256_5m.json` — `width=256` (1.38M params, from-scratch league PPO), 20,480 rounds = **5,242,880 games**.
  - `train_w256_10m.json` — `width=256` (1.38M params, from-scratch league PPO), 40,960 rounds = **10,485,760 games**.

## 3. Step-by-Step Initialization for a Cluster Agent

### Step A: Extract and set up Python environment (once)
```bash
tar -xzf slot_v2_engaging_v2.tar.gz
cd slot_v2_engaging_v2
# Load Python 3.11 module or conda if default python3 < 3.10, then:
bash scripts/setup_engaging_env.sh
```
*(Note: If the cluster already has a PyTorch+CUDA module/conda env, activate it and run `pip install --no-deps pikapro==0.2.0` instead of reinstalling PyTorch.)*

### Step B: Verify integrity & determinism on a GPU node (required before training)
Run inside an interactive GPU allocation or quick Slurm job:
```bash
source .venv/bin/activate
python scripts/verify_cluster_env.py
```
Confirm stdout reports `"cuda_available": true` and `"smoke_resume_passed": true`.

### Step C: Run the 1-hour throughput pilot (`ou_bcs_high`)
```bash
sbatch --partition=ou_bcs_high --gres=gpu:h100:1 --cpus-per-task=8 --time=01:00:00 \\
  slurm/engaging_train.sbatch configs/pilot_h100_1h.json runs/pilot_h100
```
Inspect `runs/pilot_h100/summary.json` for measured `games_per_hour`, `peak_gpu_mb`, and `status`. Because CPU simulation (`pikapro` Rust `VecEnv` on 8 cores) and GPU PPO updates both contribute to round time, use the pilot's measured `games_per_hour` to confirm wall-time sizing (increasing `--cpus-per-task=16` may increase throughput if CPU-bound).

### Step D: Launch production training
- **Single 2M-game `width=128` run (~3–4 hours):**
  ```bash
  sbatch --partition=ou_bcs_normal --gres=gpu:h100:1 --cpus-per-task=8 --time=06:00:00 \\
    slurm/engaging_train.sbatch configs/train_w128_2m.json runs/w128_2m_seed0
  ```
- **Single 5M-game `width=256` run (~10–14 hours):**
  ```bash
  sbatch --partition=ou_bcs_normal --gres=gpu:h100:1 --cpus-per-task=8 --time=24:00:00 \\
    slurm/engaging_train.sbatch configs/train_w256_5m.json runs/w256_5m_seed0
  ```
- **3-seed independent array on interruptible queue (`ou_bcs_low`, auto-requeue & auto-resume):**
  ```bash
  sbatch --partition=ou_bcs_low --gres=gpu:h100:1 --cpus-per-task=8 --time=24:00:00 --array=0-2 \\
    slurm/engaging_train.sbatch configs/train_w256_5m.json runs/w256_5m_arr
  ```
- **Resuming after a 24h wall limit (`train_w256_10m.json` or preempted job):** simply re-submit the exact same `sbatch` command pointing to the **same `OUT_DIR`**. `engaging_train.sbatch` detects `${OUT_DIR}/latest/resume.json` and resumes seamlessly with exact optimizer/RNG/snapshot continuity.

## 4. Expected Runtime & Resource Sizing
Measured on local **RTX 4080 SUPER (8 CPU threads)**:
- `width=128` (356k params): **638,134 games/hr** | 844 MB GPU | 8.3 MB/ckpt -> **~1.57 h / 1M games**, **~3.3 h / 2M games**
- `width=256` (1.38M params): **418,689 games/hr** | 1,560 MB GPU | 31.8 MB/ckpt -> **~2.39 h / 1M games**, **~12.5 h / 5M games**, **~25.0 h / 10M games**

On MIT Engaging (**A100 / H100 + 8–16 Xeon/EPYC cores**):
- Expect roughly **1.0x–1.5x** local speed on `width=128` (largely CPU-simulation-bound) and **1.2x–1.8x** local speed on `width=256` (GPU PPO updates speed up more on H100). Always confirm with the Step C pilot.
- **MIT Engaging BCS partitions (verify current limits with `sinfo`):**
  - `ou_bcs_high`: 1 H100, up to 4 h (best for Step C pilot).
  - `ou_bcs_normal`: up to 8 A100 + 8 H100, 24 h non-preempted (best for main runs).
  - `ou_bcs_low`: up to 32 A100 + 32 H100, 24 h preemptible (best for multi-seed arrays).

## 5. Artifacts to Retrieve Back to Local Workstation
When `runs/<name>/summary.json` shows `"status": "complete"`, copy back:
1. `runs/<name>/final.pt` (weights + cursor + config for Showdown evaluation)
2. `runs/<name>/summary.json` and `runs/<name>/metrics.jsonl` (throughput, GPU memory, model SHA-256, per-round curve)
3. Optional lightweight weights-only milestones: `runs/<name>/checkpoints/round-*.pt` (1.4 MB each for `w128`, 5.5 MB each for `w256`; saved every 1,024 rounds). Full resumable state stays bounded in `runs/<name>/latest/state.pt` (+ `state.prev.pt`, ~386 MB max at 32 snapshots).
"""


def _build_roster(out_path: Path) -> dict:
    aliases, forbidden = _reserved_all()
    ev = archive.strict_json(ROOT / 'tmp/m4-goal-occupied-mirrored-01/plan.json')
    eval_teams = archive.strict_json(archive.checked(ev['teams']))['teams']
    eval_fams = set(eval_teams['families'].values())
    eval_ids = set(eval_teams['ids'])

    _, _, corpora, _, _ = settings()
    corpus = corpora['train']
    packed, fams = [], set()
    for tid in corpus.team_ids:
        row = corpus.team(tid)
        fid = row['family_id']
        row_aliases = set(row.get('family_aliases', [])) | {fid}
        if tid in forbidden or tid in eval_ids or fid in eval_fams or (row_aliases & aliases):
            continue
        packed.append(row['packed_team'])
        fams.add(fid)
    require(len(packed) == 921 and len(fams) == 681, f'Expected 921 teams / 681 families, got {len(packed)}/{len(fams)}')
    payload = {'teams': len(packed), 'families': len(fams), 'packed_teams': packed}
    write_json(out_path, payload)
    return payload


def _run_cmd(args: list[str], *, cwd: Path | None = None, env: dict | None = None) -> str:
    proc = subprocess.run(args, cwd=cwd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f'Command failed ({proc.returncode}): {args}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}')
    return proc.stdout.strip()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=ROOT / 'tmp/m4-goal-slot-v2-engaging-bundle-01')
    args = p.parse_args()

    out = fresh_output(args.out)
    out.mkdir(parents=True)
    py = sys.executable

    roster_file = out / 'roster_921.json'
    roster_meta = _build_roster(roster_file)
    imit_src = ROOT / 'tmp/m4-goal-slot-v2-broad-01/imitation-best.pt'
    require(imit_src.exists(), 'Missing imitation-best.pt warmstart checkpoint')

    # 1. Exact cold-restart proof (4 rounds uninterrupted vs 2+2 paused & resumed in a fresh process).
    cr_cfg = {
        'seed': 2026112920, 'width': 128, 'cond_dim': 32, 'threads': 8, 'device': 'cuda',
        'critic_warmup_rounds': 1, 'ppo_rounds': 4, 'games_per_round': 64,
        'snapshot_every': 2, 'checkpoint_every': 2, 'max_wall_seconds': 600,
        'roster_path': str(roster_file.resolve()), 'imitation_checkpoint': str(imit_src.resolve()),
    }
    cr_cfg_path = out / 'cold_restart_config.json'
    write_json(cr_cfg_path, cr_cfg)

    _run_cmd([py, '-u', 'scripts/selfplay_slot_v2_train.py', '--config', str(cr_cfg_path),
              '--out', str(out / 'cr_control')], cwd=ROOT)
    _run_cmd([py, '-u', 'scripts/selfplay_slot_v2_train.py', '--config', str(cr_cfg_path),
              '--out', str(out / 'cr_paused'), '--pause-after-rounds', '2'], cwd=ROOT)
    _run_cmd([py, '-u', 'scripts/selfplay_slot_v2_train.py',
              '--resume-from', str(out / 'cr_paused/latest/resume.json'),
              '--out', str(out / 'cr_resumed')], cwd=ROOT)

    s_ctrl = json.loads((out / 'cr_control/summary.json').read_text(encoding='utf-8'))
    s_res = json.loads((out / 'cr_resumed/summary.json').read_text(encoding='utf-8'))
    require(s_ctrl['model_sha256'] == s_res['model_sha256'] and s_ctrl['cursor'] == s_res['cursor'],
            f'Cold restart diverged! ctrl={s_ctrl["model_sha256"]} vs res={s_res["model_sha256"]}')
    print(f'COLD RESTART PROOF PASS: exact model_sha256={s_ctrl["model_sha256"][:16]} cursor={s_ctrl["cursor"]}', flush=True)

    # 2. Local RTX 4080 SUPER throughput & GPU memory benchmark for width=128 (356k) vs width=256 (1.38M).
    bench = {}
    for label, width, cond_dim, init_ckpt in (
        ('w128_356k', 128, 32, str(imit_src.resolve())),
        ('w256_1380k', 256, 64, None),
    ):
        bcfg = {
            'seed': 2026112921, 'width': width, 'cond_dim': cond_dim, 'threads': 8, 'device': 'cuda',
            'critic_warmup_rounds': 2, 'ppo_rounds': 32, 'games_per_round': 256,
            'snapshot_every': 16, 'checkpoint_every': 32, 'max_wall_seconds': 600,
            'roster_path': str(roster_file.resolve()), 'imitation_checkpoint': init_ckpt,
        }
        bp = out / f'bench_{label}.json'
        write_json(bp, bcfg)
        _run_cmd([py, '-u', 'scripts/selfplay_slot_v2_train.py', '--config', str(bp),
                  '--out', str(out / f'bench_{label}')], cwd=ROOT)
        bs = json.loads((out / f'bench_{label}/summary.json').read_text(encoding='utf-8'))
        ckpt_bytes = (out / f'bench_{label}/latest/state.pt').stat().st_size
        bench[label] = {
            'parameters': bs['parameters'],
            'games_per_hour': bs['games_per_hour'],
            'peak_gpu_mb': bs['peak_gpu_mb'],
            'checkpoint_mb': ckpt_bytes / (1024 ** 2),
            'hours_per_1m_games': 1_000_000 / bs['games_per_hour'],
        }
        print(f'BENCH {label}: params={bs["parameters"]:,} gph={bs["games_per_hour"]:,.0f} '
              f'gpu={bs["peak_gpu_mb"]:.1f}MB ckpt={ckpt_bytes/(1024**2):.1f}MB '
              f'(1M games ~ {1e6/bs["games_per_hour"]:.2f}h)', flush=True)

    # 3. Assemble clean, uploadable Engaging training archive (.tar.gz).
    stage = out / 'stage'
    stage.mkdir()
    py_files = sorted(import_closure(ROOT, TRAIN_ROOTS))
    for rel in py_files:
        dst = stage / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dst)
    for init_rel in ('config/__init__.py', 'src/__init__.py', 'src/doubles/__init__.py', 'src/doubles/selfplay/__init__.py'):
        if (ROOT / init_rel).exists() and not (stage / init_rel).exists():
            (stage / init_rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / init_rel, stage / init_rel)

    (stage / 'data').mkdir()
    shutil.copy2(roster_file, stage / 'data/roster_921.json')
    shutil.copy2(imit_src, stage / 'data/imitation_warmstart.pt')

    (stage / 'configs').mkdir()
    write_json(stage / 'configs/pilot_h100_1h.json', {
        'seed': 2026112930, 'width': 256, 'cond_dim': 64, 'threads': 8, 'device': 'cuda',
        'critic_warmup_rounds': 8, 'ppo_rounds': 512, 'games_per_round': 256,
        'snapshot_every': 32, 'max_snapshots': 24, 'checkpoint_every': 64,
        'max_wall_seconds': 3300, 'roster_path': 'data/roster_921.json',
    })
    write_json(stage / 'configs/train_w128_2m.json', {
        'seed': 2026112931, 'width': 128, 'cond_dim': 32, 'threads': 8, 'device': 'cuda',
        'critic_warmup_rounds': 16, 'ppo_rounds': 8192, 'games_per_round': 256,
        'snapshot_every': 64, 'max_snapshots': 32, 'checkpoint_every': 128,
        'max_wall_seconds': 82800, 'roster_path': 'data/roster_921.json',
        'imitation_checkpoint': 'data/imitation_warmstart.pt',
    })
    write_json(stage / 'configs/train_w256_5m.json', {
        'seed': 2026112932, 'width': 256, 'cond_dim': 64, 'threads': 8, 'device': 'cuda',
        'critic_warmup_rounds': 16, 'ppo_rounds': 20480, 'games_per_round': 256,
        'snapshot_every': 64, 'max_snapshots': 32, 'checkpoint_every': 128,
        'max_wall_seconds': 82800, 'roster_path': 'data/roster_921.json',
    })
    write_json(stage / 'configs/train_w256_10m.json', {
        'seed': 2026112934, 'width': 256, 'cond_dim': 64, 'threads': 8, 'device': 'cuda',
        'critic_warmup_rounds': 16, 'ppo_rounds': 40960, 'games_per_round': 256,
        'snapshot_every': 64, 'max_snapshots': 32, 'checkpoint_every': 128,
        'max_wall_seconds': 82800, 'roster_path': 'data/roster_921.json',
    })
    write_json(stage / 'configs/smoke_resume.json', {
        'seed': 2026112933, 'width': 128, 'cond_dim': 32, 'threads': 4, 'device': 'cuda',
        'critic_warmup_rounds': 1, 'ppo_rounds': 2, 'games_per_round': 64,
        'snapshot_every': 1, 'checkpoint_every': 1, 'max_wall_seconds': 300,
        'roster_path': 'data/roster_921.json', 'imitation_checkpoint': 'data/imitation_warmstart.pt',
    })

    (stage / 'slurm').mkdir()
    (stage / 'slurm/engaging_train.sbatch').write_text(ENGAGING_SBATCH, encoding='utf-8', newline='\n')
    (stage / 'scripts/setup_engaging_env.sh').write_text(SETUP_SH, encoding='utf-8', newline='\n')
    (stage / 'scripts/verify_cluster_env.py').write_text(VERIFY_ENV_PY, encoding='utf-8', newline='\n')
    (stage / 'AGENT_README.md').write_text(AGENT_README_MD, encoding='utf-8', newline='\n')
    (stage / 'requirements-linux.txt').write_text(
        'pikapro==0.2.0\nnumpy>=1.26,<3\ntorch>=2.4\n', encoding='utf-8', newline='\n'
    )

    checksums = {}
    for f in sorted(stage.rglob('*')):
        if f.is_file():
            checksums[f.relative_to(stage).as_posix()] = file_hash(f)
    write_json(stage / 'CHECKSUMS.json', checksums)

    archive_path = out / 'slot_v2_engaging_v2.tar.gz'
    with tarfile.open(archive_path, 'w:gz') as tar:
        tar.add(stage, arcname='slot_v2_engaging_v2')

    # 4. Clean-extraction verification outside the repository using the packaged verify_cluster_env.py!
    with tempfile.TemporaryDirectory(prefix='slotv2-engaging-clean-') as tmpdir:
        with tarfile.open(archive_path, 'r:gz') as tar:
            tar.extractall(tmpdir)
        ext = Path(tmpdir) / 'slot_v2_engaging_v2'
        # Copy pikapro wheel dir into PYTHONPATH only for local Windows check (on Linux pip installs pikapro==0.2.0).
        env = dict(os.environ)
        env['PYTHONPATH'] = str(ROOT / 'tmp/vgc-reset-research-20261125/package')
        verify_out = _run_cmd([py, '-u', 'scripts/verify_cluster_env.py'], cwd=ext, env=env)
        verify_res = json.loads(verify_out)
        require(verify_res.get('smoke_resume_passed') is True, 'Cluster verification script did not pass')
        print(f'CLEAN EXTRACTION VERIFY_CLUSTER_ENV PASS: files={verify_res["verified_files"]} '
              f'sha256={verify_res["smoke_model_sha256"][:16]}', flush=True)

    report = {
        'schema': 'slot-v2-engaging-handoff-v2',
        'archive': binding(archive_path),
        'archive_mb': archive_path.stat().st_size / (1024 ** 2),
        'roster': {'teams': roster_meta['teams'], 'families': roster_meta['families']},
        'cold_restart_proof': {'passed': True, 'model_sha256': s_ctrl['model_sha256'], 'cursor': s_ctrl['cursor']},
        'clean_extraction_verify': verify_res,
        'benchmarks_rtx4080_super': bench,
    }
    write_json(out / 'report.json', report)
    print(f'Wrote {out / "report.json"} | archive={archive_path} ({report["archive_mb"]:.2f} MB)', flush=True)


if __name__ == '__main__':
    main()
