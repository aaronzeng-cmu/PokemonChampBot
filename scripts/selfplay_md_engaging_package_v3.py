"""Build the self-contained MIT Engaging Regulation M-D v3 training + best-team discovery bundle.

Produces ``tmp/md-engaging-bundle-03/slot_v2_md_engaging_v3.tar.gz``, containing:
  1. Complete Python closure (``scripts/selfplay_slot_v2_train.py`` with spread-prioritized sampling
     and permanently pinned historical anchors, ``scripts/evaluate_md_team_pool.py`` for pool-wide
     best-team ranking, ``config/regulation.py``, ``src/doubles/selfplay/*``).
  2. Official PyPI ``pikapro==0.3.0`` pinned in ``requirements-linux.txt`` (no Rust build).
  3. Promoted 20.97M-game M-D v2 parent checkpoint (``data/parent_md_tranche_v2_5m_seed0.pt``) for
     ``--transfer-from`` (advancing ``20.97M -> 26.21M`` cumulative games), plus permanently pinned
     historical anchors (``data/anchor_w256_10m.pt`` and ``data/anchor_md_v1_5m.pt``).
  4. Spread-prioritized ``data/roster_md.json``, copied from ``--roster`` (default
     ``md_train_roster_v3.json``; the Dec 8 refresh is ``md_train_roster_v4.json``), 100% family-disjoint
     from ``md_dev_pool_v1``, ``md_final_panel_v1``, and sealed ``md_final_panel_v2``. The runbook's
     counts are computed from the packaged roster.
  5. Full ``data/md_competitive_teams.json`` + ``data/reg_md_team.txt`` for GPU pool-wide best-team
     ranking on the cluster.
  6. Low-LR / low-entropy continuation configs (``md_tranche_v3_5m_spread_prio.json``,
     ``md_tranche_v3_5m_published_only.json``, ``md_smoke_v3_transfer.json``), Slurm scripts,
     verification gate, checksums, and runbook.
"""
from __future__ import annotations

import argparse
import json
import py_compile
import shutil
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION  # noqa: E402
from src.doubles.selfplay.common import binding, fresh_output, require  # noqa: E402
from src.doubles.selfplay.provenance import file_hash, write_json  # noqa: E402
from src.doubles.selfplay.validation_sources import import_closure  # noqa: E402

TRAIN_ROOTS = (
    'scripts/selfplay_slot_v2_train.py',
    'scripts/evaluate_md_team_pool.py',
    'src/doubles/selfplay/md_channel_session.py',
)

DATA_DIR = ROOT / 'data' / REGULATION.slug
PARENT_CKPT = ROOT / 'cluster_artifacts/md_tranche_v2_5m_85md_seed0/final.pt'
ANCHOR_W256 = ROOT / 'cluster_artifacts/w256_10m_seed0/final.pt'
ANCHOR_V1 = ROOT / 'cluster_artifacts/md_tranche_5m_seed0/final.pt'
ROSTER_V3 = DATA_DIR / 'md_train_roster_v3.json'  # default; --roster selects a newer one
DEV_POOL_MD = DATA_DIR / 'md_dev_pool_v1.json'
COMP_TEAMS_MD = DATA_DIR / 'md_competitive_teams.json'
OWN_TEAM_MD = ROOT / 'teams' / REGULATION.team_filename
DEX_MD = DATA_DIR / 'showdown_dex_fa76963.json'


SETUP_ENGAGING_SH = """#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN="${PYTHON_BIN:-}"
if [[ -z "$PYTHON_BIN" ]]; then
  for cand in python3.11 python3.12 python3.10 python3; do
    if command -v "$cand" >/dev/null 2>&1; then
      PYTHON_BIN="$(command -v "$cand")"
      break
    fi
  done
fi
if [[ -z "$PYTHON_BIN" ]]; then
  echo "ERROR: No python3 (>=3.10) found on PATH. Load a Python module first (e.g., module load python/3.11)." >&2
  exit 1
fi

VENV_DIR="${VENV_DIR:-$ROOT/.venv}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$ROOT/.pip-cache}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$ROOT/.cache}"
echo "[setup] Using Python: $PYTHON_BIN ($("$PYTHON_BIN" --version))"
echo "[setup] Creating venv at: $VENV_DIR"
"$PYTHON_BIN" -m venv "$VENV_DIR"

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"
python -m pip install --upgrade pip wheel setuptools
python -m pip install -r "$ROOT/requirements-linux.txt"

python - <<'PY'
import sys, torch, numpy, pikapro, scipy, psutil
print(f"[setup] python={sys.version.split()[0]} pikapro={pikapro.__version__} numpy={numpy.__version__} torch={torch.__version__} cuda_available={torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"[setup] gpu={torch.cuda.get_device_name(0)} count={torch.cuda.device_count()}")
PY
echo "[setup] DONE (pikapro==0.3.0 installed directly from PyPI, no Rust build)."
echo "[setup] Next step: python -u scripts/verify_md_cluster_env.py"
"""


VERIFY_MD_CLUSTER_V3_PY = '''"""Verify the Regulation M-D v3 cluster bundle: checksums, pikapro 0.3.0, roster v3, pinned anchors, and cold restart."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION  # noqa: E402
from src.doubles.selfplay.common import require  # noqa: E402
from src.doubles.selfplay.native_slot_policy import SlotObservation  # noqa: E402
from src.doubles.selfplay.native_slot_policy_v2 import NativeSlotPolicyV2  # noqa: E402
from src.doubles.selfplay.pikapro_env import FORMAT, load_pikapro  # noqa: E402
from src.doubles.selfplay.provenance import file_hash  # noqa: E402


def verify_checksums() -> int:
    manifest = json.loads((ROOT / 'CHECKSUMS.json').read_text(encoding='utf-8'))
    for rel, expected in manifest.items():
        p = ROOT / rel
        require(p.is_file(), f'Missing packaged file: {rel}')
        actual = file_hash(p)
        require(actual == expected, f'Checksum mismatch on {rel}: expected {expected[:12]} got {actual[:12]}')
    return len(manifest)


def verify_md_mechanics_and_validation(pk) -> dict:
    from pikapro.rl import ChannelSession, VecEnv

    require(REGULATION.code == 'MD', f'Unexpected regulation switch: {REGULATION}')
    ver = str(getattr(pk, '__version__', ''))
    require(ver.startswith('0.3.'), f'Expected official pikapro 0.3.x wheel, got {ver}')

    for fmt in (REGULATION.doubles_format, f'{REGULATION.doubles_format}bo3', REGULATION.singles_format):
        cs = ChannelSession(fmt, masks='joint', username='p1')
        require(cs.format in ('championsvgc', 'championsbss'), f'Unexpected ChannelSession preset for {fmt}: {cs.format}')

    roster = json.loads((ROOT / 'data/roster_md.json').read_text(encoding='utf-8'))
    dev_pool = json.loads((ROOT / 'data/md_dev_pool_v1.json').read_text(encoding='utf-8'))

    bad_roster = []
    for idx, packed in enumerate(roster['packed_teams']):
        probs = pk.validate(packed, FORMAT)
        if probs:
            bad_roster.append((idx, probs[:2]))
    require(not bad_roster, f'pikapro 0.3.0 rejected {len(bad_roster)} roster_md teams: {bad_roster[:5]}')

    bad_dev = []
    for t in dev_pool['teams']:
        probs = pk.validate(t['packed_team'], FORMAT)
        if probs:
            bad_dev.append((t['team_id'], probs[:2]))
    require(not bad_dev, f'pikapro 0.3.0 rejected {len(bad_dev)} dev teams: {bad_dev[:5]}')

    # 64-game native VecEnv stress test across published-spread M-D v3 teams in CTS & OTS
    pub_ids = roster['md_published_indices']
    all_teams = roster['packed_teams']
    rng = np.random.default_rng(20261206)
    pairs = []
    for i in range(32):
        t0 = all_teams[int(pub_ids[(i * 7) % len(pub_ids)])]
        t1 = all_teams[int(pub_ids[(i * 7 + 13) % len(pub_ids)])]
        pairs.append((t0, t1))

    stress_games = 0
    for ots in (False, True):
        env = VecEnv(FORMAT, n=len(pairs), teams=pairs, ots=ots,
                     threads=min(8, os.cpu_count() or 4), masks='joint', opponent='random',
                     reward='terminal', hp='percent', max_turns=200, spin_us=0)
        step = env.reset(seed=700 + int(ots))
        active = np.ones(len(pairs), dtype=bool)
        turns = 0
        while active.any() and turns < 400:
            turns += 1
            lanes, sides = np.nonzero(step.needs_action & active[:, None])
            wire = np.full((len(pairs), 2), -1, dtype=np.int64)
            for l, s in zip(lanes, sides, strict=True):
                legal = np.flatnonzero(step.masks[l, s])
                wire[l, s] = int(legal[int(rng.integers(len(legal)))])
            step = env.step(wire)
            require(not step.truncated[active].any() and not env.take_errors(), 'Native M-D stress game failed')
            active[step.terminated] = False
        require(not active.any(), 'Native M-D stress game did not terminate')
        stress_games += len(pairs)
        del env

    return {
        'pikapro_version': ver,
        'validated_roster_teams': len(roster['packed_teams']),
        'validated_real_md_teams': int(roster['real_md_count']),
        'validated_real_md_families': int(roster['real_md_families']),
        'validated_published_spread_teams': int(roster['real_md_published_count']),
        'validated_exact_6of6_teams': int(roster['real_md_exact_6of6_count']),
        'validated_dev_teams': len(dev_pool['teams']),
        'stress_games_terminal': stress_games,
    }


def verify_transfer_cold_restart() -> dict:
    py = sys.executable
    cfg = ROOT / 'configs/md_smoke_v3_transfer.json'
    parent = ROOT / 'data/parent_md_tranche_v2_5m_seed0.pt'
    with tempfile.TemporaryDirectory(prefix='md-v3-smoke-verify-') as tmpd:
        td = Path(tmpd)
        for cmd in (
            [py, '-u', 'scripts/selfplay_slot_v2_train.py', '--config', str(cfg),
             '--transfer-from', str(parent), '--out', str(td / 'ctrl')],
            [py, '-u', 'scripts/selfplay_slot_v2_train.py', '--config', str(cfg),
             '--transfer-from', str(parent), '--out', str(td / 'paused'), '--pause-after-rounds', '1'],
            [py, '-u', 'scripts/selfplay_slot_v2_train.py',
             '--resume-from', str(td / 'paused/latest/resume.json'), '--out', str(td / 'resumed')],
        ):
            proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(f'Smoke command failed:\\nCMD: {cmd}\\nSTDOUT:\\n{proc.stdout}\\nSTDERR:\\n{proc.stderr}')
        s_ctrl = json.loads((td / 'ctrl/summary.json').read_text(encoding='utf-8'))
        s_res = json.loads((td / 'resumed/summary.json').read_text(encoding='utf-8'))
        require(s_ctrl['model_sha256'] == s_res['model_sha256'],
                f'Cold restart model hash mismatch: {s_ctrl["model_sha256"]} vs {s_res["model_sha256"]}')
        require(s_ctrl['cursor'] == s_res['cursor'], f'Cursor mismatch: {s_ctrl["cursor"]} vs {s_res["cursor"]}')
        require(s_ctrl['cursor']['inherited_games'] == 20971520,
                f'Expected inherited_games=20971520, got {s_ctrl["cursor"]}')
        require(s_ctrl['cursor']['games'] == 128, f'Expected 128 smoke games, got {s_ctrl["cursor"]}')
        saved_state = torch.load(td / 'resumed/latest/state.pt', weights_only=False, map_location='cpu')
        require(int(saved_state.get('pinned_count', 0)) == 3,
                f'Expected 3 pinned anchors (v2 + w256 + v1), got {saved_state.get("pinned_count")}')
        return {
            'smoke_transfer_cold_restart_passed': True,
            'pinned_anchor_count': int(saved_state['pinned_count']),
            'inherited_games': s_ctrl['cursor']['inherited_games'],
            'md_smoke_games': s_ctrl['cursor']['games'],
            'model_sha256': s_ctrl['model_sha256'],
            'smoke_games_per_hour': round(s_ctrl['games_per_hour'], 1),
        }


def eval_vs_parent(ckpt_path: Path, *, games_per_pair: int = 2, threads: int = 8) -> dict:
    """Fast mirrored native M-D head-to-head of candidate checkpoint vs promoted v2 parent."""
    pk = load_pikapro()
    from pikapro.rl import VecEnv, action_table

    dev = json.loads((ROOT / 'data/md_dev_pool_v1.json').read_text(encoding='utf-8'))
    teams = dev['teams']
    carry = [t for t in teams if t['cohort'] == 'carryover']
    newc = [t for t in teams if t['cohort'] == 'newcomer']
    matchups = []
    for cohort, group in (('carryover', carry), ('newcomer', newc)):
        for i in range(len(group)):
            t0 = group[i]['packed_team']
            t1 = group[(i + 1) % len(group)]['packed_team']
            for mode in ('cts', 'ots'):
                for _g in range(games_per_pair):
                    matchups.append((cohort, mode, t0, t1))

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    probe = VecEnv(FORMAT, n=1, teams=((teams[0]['packed_team'], teams[1]['packed_team']),),
                   threads=1, masks='joint', opponent='external', reward='terminal', hp='percent')
    layout = SlotObservation.from_columns(probe.observation['columns'])
    slot_size = pk.ActionSpace(FORMAT).slot_size
    del probe

    def _load(path: Path):
        raw = torch.load(path, weights_only=True, map_location='cpu')
        mcfg = raw['config']
        m = NativeSlotPolicyV2(layout, action_table(FORMAT), slot_size,
                               width=int(mcfg['width']), cond_dim=int(mcfg['cond_dim'])).to(device).eval()
        m.load_state_dict(raw['model'], strict=True)
        return m

    cand = _load(ckpt_path)
    base = _load(ROOT / 'data/parent_md_tranche_v2_5m_seed0.pt')

    results_by_cohort = {'carryover': [], 'newcomer': []}
    for mode in ('cts', 'ots'):
        sub = [m for m in matchups if m[1] == mode]
        pairs, cand_sides, cohorts = [], [], []
        for cohort, _, t0, t1 in sub:
            pairs.append((t0, t1)); cand_sides.append(0); cohorts.append(cohort)
            pairs.append((t0, t1)); cand_sides.append(1); cohorts.append(cohort)
        cand_sides_arr = np.asarray(cand_sides, dtype=np.int64)
        env = VecEnv(FORMAT, n=len(pairs), teams=pairs, ots=(mode == 'ots'),
                     threads=threads, masks='joint', opponent='external',
                     reward='terminal', hp='percent', max_turns=200, spin_us=0)
        step = env.reset(seed=93000 + int(mode == 'ots'))
        active = np.ones(len(pairs), dtype=bool)
        rewards = np.zeros((len(pairs), 2), dtype=np.int8)
        while active.any():
            lanes, sides = np.nonzero(step.needs_action & active[:, None])
            obs = np.stack([layout.encode(step.obs[l, s], env.view(int(l), int(s))) for l, s in zip(lanes, sides, strict=True)])
            mask = step.masks[lanes, sides]
            wire = np.full((len(pairs), 2), -1, dtype=np.int64)
            is_c = (sides == cand_sides_arr[lanes])
            for flag, mdl in ((True, cand), (False, base)):
                sel = np.flatnonzero(is_c == flag)
                if len(sel) == 0:
                    continue
                with torch.inference_mode():
                    lp, _ = mdl(torch.as_tensor(obs[sel], device=device), torch.as_tensor(mask[sel], device=device))
                    acts = lp.argmax(dim=1).cpu().numpy()
                wire[lanes[sel], sides[sel]] = acts
            step = env.step(wire)
            require(not step.truncated[active].any() and not env.take_errors(), 'Eval game truncated/failed')
            ended = np.flatnonzero(active & step.terminated)
            if len(ended):
                rewards[ended] = step.reward[ended]
                active[ended] = False
        del env
        for idx, cohort in enumerate(cohorts):
            r = int(rewards[idx, cand_sides[idx]])
            results_by_cohort[cohort].append(0.5 * (r + 1))

    all_scores = results_by_cohort['carryover'] + results_by_cohort['newcomer']
    return {
        'checkpoint': str(ckpt_path),
        'opponent': 'data/parent_md_tranche_v2_5m_seed0.pt (promoted 20.97M M-D v2 parent)',
        'total_mirrored_games': len(all_scores),
        'overall_win_rate': round(float(np.mean(all_scores)), 4),
        'carryover_win_rate': round(float(np.mean(results_by_cohort['carryover'])), 4),
        'newcomer_win_rate': round(float(np.mean(results_by_cohort['newcomer'])), 4),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--skip-smoke', action='store_true')
    ap.add_argument('--eval-checkpoint', type=Path, default=None)
    args = ap.parse_args()

    if args.eval_checkpoint is not None:
        print(json.dumps(eval_vs_parent(args.eval_checkpoint), indent=2), flush=True)
        return

    t0 = time.perf_counter()
    n_files = verify_checksums()
    pk = load_pikapro()
    mech = verify_md_mechanics_and_validation(pk)
    smoke = {} if args.skip_smoke else verify_transfer_cold_restart()
    out = {
        'verified_files': n_files,
        'cuda_available': torch.cuda.is_available(),
        'gpu_name': torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',
        **mech,
        **smoke,
        'elapsed_seconds': round(time.perf_counter() - t0, 2),
    }
    print(json.dumps(out, indent=2), flush=True)


if __name__ == '__main__':
    main()
'''


ENGAGING_MD_V3_SBATCH = """#!/usr/bin/env bash
#SBATCH --job-name=pkmn-md-v3
#SBATCH --partition=ou_bcs_normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --signal=B:TERM@240
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$ROOT"
mkdir -p logs runs

RUN_NAME="${RUN_NAME:-md_tranche_v3_5m_spread_prio_seed0}"
CONFIG="${CONFIG:-configs/md_tranche_v3_5m_spread_prio.json}"
PARENT_CKPT="${PARENT_CKPT:-data/parent_md_tranche_v2_5m_seed0.pt}"
THREADS="${THREADS:-16}"
SEED_OFFSET="${SEED_OFFSET:-0}"
OUT_DIR="runs/${RUN_NAME}"
RESUME_JSON="${OUT_DIR}/latest/resume.json"

# shellcheck disable=SC1091
source "$ROOT/.venv/bin/activate"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

echo "[sbatch] host=$(hostname) job=${SLURM_JOB_ID:-local} run=${RUN_NAME} config=${CONFIG} threads=${THREADS}"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

if [[ -f "$RESUME_JSON" ]]; then
  echo "[sbatch] Resuming from existing checkpoint: $RESUME_JSON"
  TRAIN_ARGS=(--resume-from "$RESUME_JSON" --out "$OUT_DIR")
else
  echo "[sbatch] Starting Regulation M-D v3 tranche from: $PARENT_CKPT"
  TRAIN_ARGS=(--config "$CONFIG" --transfer-from "$PARENT_CKPT" --threads "$THREADS" --seed-offset "$SEED_OFFSET" --out "$OUT_DIR")
fi

# --signal=B:TERM@240 reaches only this shell. Forward it so the trainer checkpoints and exits as
# signal_stopped, then requeue: Slurm never requeues a job that hits its time limit by itself.
python -u scripts/selfplay_slot_v2_train.py "${TRAIN_ARGS[@]}" &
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


EVAL_BEST_TEAMS_SBATCH = """#!/usr/bin/env bash
#SBATCH --job-name=pkmn-md-pool-eval
#SBATCH --partition=ou_bcs_normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$ROOT"
mkdir -p logs runs

CKPT="${CKPT:-data/parent_md_tranche_v2_5m_seed0.pt}"
SPREAD_FILTER="${SPREAD_FILTER:-published}"
STAGE1_OPP="${STAGE1_OPP:-24}"
TOP_K="${TOP_K:-24}"
STAGE2_SEEDS="${STAGE2_SEEDS:-2}"
OUT_JSON="${OUT_JSON:-runs/best_teams_${SPREAD_FILTER}.json}"

# shellcheck disable=SC1091
source "$ROOT/.venv/bin/activate"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

python -u scripts/evaluate_md_team_pool.py \
  --checkpoint "$CKPT" \
  --pool data/md_competitive_teams.json \
  --include-own-team data/reg_md_team.txt \
  --spread-filter "$SPREAD_FILTER" \
  --stage1-opponents "$STAGE1_OPP" \
  --top-k "$TOP_K" \
  --stage2-seeds "$STAGE2_SEEDS" \
  --modes cts,ots \
  --threads 16 \
  --batch-games 256 \
  --out "$OUT_JSON"
"""


CLUSTER_AGENT_README_V3 = """# MIT Engaging Cluster Runbook — Regulation M-D v3 Self-Play & Pool-Wide Best-Team Discovery

Self-contained Linux GPU bundle for **MIT Engaging** (`ou_bcs_normal` / `mit_normal_gpu`, 1× A100 / L40S / H100 + 16 CPUs).

## What Changed vs v2
1. **Spread-prioritized Regulation M-D roster (`data/roster_md.json`):** @@ROSTER_LINE@@
   - Prioritizes teams with **actual published Pokepaste spreads** (@@PUBLISHED_LINE@@) over OTS nature-inferred teams (@@INFERRED_LINE@@).
2. **Low-LR / low-entropy continuation from promoted v2 (`data/parent_md_tranche_v2_5m_seed0.pt`):**
   - Advances **`20.97M -> 26.21M`** cumulative games (`+5.24M` games) with `ppo_lr: 4e-5 -> 5e-6`, `entropy: 0.002 -> 0.0005`, `critic_warmup_rounds: 0`.
   - **3 permanently pinned historical anchors** (`v2` parent + `anchor_w256_10m.pt` + `anchor_md_v1_5m.pt`) that are never evicted from the 32-slot league pool, preventing late-stage policy drift.
3. **Two ready-to-run Doubles v3 configs:**
   - `configs/md_tranche_v3_5m_spread_prio.json` (**Recommended default**): `70%` published-spread real M-D teams (with `2×` upweighting of 6/6 exact Pokepastes), `20%` inferred-OTS M-D breadth, `10%` carryover anti-forgetting.
   - `configs/md_tranche_v3_5m_published_only.json`: `100%` published-spread real M-D teams (@@PUBONLY_LINE@@, `2×` upweighting of 6/6 exact Pokepastes).
4. **Built-in Pool-Wide Best-Team Discovery (`scripts/evaluate_md_team_pool.py` + `slurm/eval_best_teams_md.sbatch`):**
   - Ranks the full Reg M-D pool (and benchmarks `data/reg_md_team.txt` alongside it) by symmetric bot win rate, Wilson 95% CIs, and Bradley-Terry Elo, followed by a full mirrored Top-K round-robin!

---

## Step-by-Step Execution

### Step 1 — Extract & Install Venv (~60s, no Rust compile)
```bash
tar -xzf slot_v2_md_engaging_v3.tar.gz
cd slot_v2_md_engaging_v3
bash scripts/setup_engaging_env.sh
```

### Step 2 — Mandatory Verification & Cold-Restart Gate
```bash
source .venv/bin/activate
python -u scripts/verify_md_cluster_env.py
```
Expect `pikapro_version: "0.3.0"`, `validated_roster_teams: @@ROSTER_TEAMS@@`, `pinned_anchor_count: 3`, `inherited_games: 20971520`, `smoke_transfer_cold_restart_passed: true`, and exact `model_sha256` match.

### Step 3 — Launch Full 5.24M Doubles v3 Tranche (`20.97M -> 26.21M`)
Default spread-prioritized config (recommended):
```bash
sbatch slurm/train_slot_v2_md_v3.sbatch
```
Or 100% published-spread real M-D teams:
```bash
RUN_NAME=md_tranche_v3_5m_pubonly_seed0 CONFIG=configs/md_tranche_v3_5m_published_only.json sbatch slurm/train_slot_v2_md_v3.sbatch
```

### Step 4 — Quick Native Eval vs v2 Parent & Pool-Wide Best-Team Discovery
```bash
python -u scripts/verify_md_cluster_env.py --eval-checkpoint runs/md_tranche_v3_5m_spread_prio_seed0/final.pt
CKPT=runs/md_tranche_v3_5m_spread_prio_seed0/final.pt SPREAD_FILTER=published sbatch slurm/eval_best_teams_md.sbatch
# Optional full-pool (all 919 families, published + inferred):
CKPT=runs/md_tranche_v3_5m_spread_prio_seed0/final.pt SPREAD_FILTER=all STAGE1_OPP=16 TOP_K=24 sbatch slurm/eval_best_teams_md.sbatch
```

### Step 5 — Copy Back for Local Showdown `fa76963` Final Confirmation on Sealed `md_final_panel_v2.json`
Copy back `runs/<RUN_NAME>/{final.pt,summary.json,metrics.jsonl,checkpoints/}` and `runs/best_teams_*.json`.
"""


def readme_for(roster_path: Path, top_name: str = 'slot_v2_md_engaging_v3') -> str:
    """The runbook with the counts of the roster actually packaged."""
    r = json.loads(roster_path.read_text(encoding='utf-8'))
    pub = len(r['md_published_indices'])
    tokens = {
        '@@ROSTER_LINE@@': (f"`{r['teams']:,}` pikapro-0.3.0-validated teams (`{r['carryover_count']:,}` carryover + "
                            f"**`{r['real_md_count']:,}` real competitive M-D teams across `{r['real_md_families']:,}` "
                            f"unique families and `{r['real_md_unique_species']}` species**; source `{roster_path.name}`, "
                            "100% family-disjoint from `md_dev_pool_v1`, `md_final_panel_v1` and the sealed 60-family "
                            "`md_final_panel_v2`)."),
        '@@PUBLISHED_LINE@@': f"`{pub:,}` published 4–6/6 spread teams incl. `{r['real_md_exact_6of6_count']:,}` full 6/6 exact Pokepastes",
        '@@INFERRED_LINE@@': f"`{r['real_md_inferred_count']:,}` breadth pool",
        '@@PUBONLY_LINE@@': f"`{pub:,}` teams / `{r['real_md_published_families']:,}` families",
        '@@ROSTER_TEAMS@@': str(r['teams']),
    }
    text = CLUSTER_AGENT_README_V3.replace('slot_v2_md_engaging_v3', top_name)
    for token, value in tokens.items():
        require(token in text, f'README token {token} missing')
        text = text.replace(token, value)
    return text


def write_text_lf(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.replace('\r\n', '\n'), encoding='utf-8', newline='\n')


def copy_python_closure(stage: Path) -> list[str]:
    files = import_closure(ROOT, TRAIN_ROOTS)
    copied = []
    for rel in files:
        src = ROOT / rel
        dst = stage / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        copied.append(rel)
    for extra in ('config/__init__.py', 'src/__init__.py', 'src/doubles/__init__.py', 'src/doubles/selfplay/__init__.py'):
        src = ROOT / extra
        dst = stage / extra
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_file():
            shutil.copy2(src, dst)
        else:
            write_text_lf(dst, '')
        if extra not in copied:
            copied.append(extra)
    return sorted(set(copied))


def make_configs(stage: Path) -> None:
    base = {
        'schema': 'slot-v2-md-transfer-v3',
        'width': 256,
        'cond_dim': 64,
        'threads': 16,
        'device': 'cuda',
        'critic_warmup_rounds': 0,
        'ppo_epochs': 3,
        'ppo_minibatch': 512,
        'ppo_lr': 4.0e-5,
        'ppo_lr_min': 5.0e-6,
        'clip_ratio': 0.2,
        'value_coef': 0.5,
        'entropy_coef_start': 0.002,
        'entropy_coef_end': 0.0005,
        'target_kl': 0.025,
        'max_grad_norm': 0.5,
        'gamma': 0.99,
        'gae_lambda': 0.95,
        'snapshot_every': 64,
        'max_snapshots': 32,
        'checkpoint_every': 128,
        'eval_checkpoint_every': 1024,
        'max_wall_seconds': 82800,
        'wall_safety_margin_seconds': 180,
        'roster_path': 'data/roster_md.json',
        'imitation_checkpoint': None,
        'regulation': REGULATION.code,
        'pinned_anchor_checkpoints': [
            'data/anchor_w256_10m.pt',
            'data/anchor_md_v1_5m.pt',
        ],
    }
    configs = {
        'configs/md_smoke_v3_transfer.json': {
            **base,
            'seed': 2026120601,
            'threads': 4,
            'ppo_rounds': 2,
            'games_per_round': 64,
            'ppo_minibatch': 256,
            'snapshot_every': 1,
            'checkpoint_every': 1,
            'eval_checkpoint_every': 1,
            'md_published_sample_prob': 0.70,
            'md_exact_boost': 2.0,
            'md_team_sample_prob': 0.90,
        },
        'configs/md_tranche_v3_5m_spread_prio.json': {
            **base,
            'seed': 2026120610,
            'ppo_rounds': 20480,
            'games_per_round': 256,
            'md_published_sample_prob': 0.70,
            'md_exact_boost': 2.0,
            'md_team_sample_prob': 0.90,
        },
        'configs/md_tranche_v3_5m_published_only.json': {
            **base,
            'seed': 2026120620,
            'ppo_rounds': 20480,
            'games_per_round': 256,
            'md_published_sample_prob': 1.0,
            'md_exact_boost': 2.0,
            'md_team_sample_prob': 1.0,
        },
    }
    for rel, payload in configs.items():
        write_json(stage / rel, payload)


def build_tarball(stage: Path, tar_path: Path, top_name: str) -> None:
    with tarfile.open(tar_path, 'w:gz', format=tarfile.PAX_FORMAT) as tf:
        for path in sorted(stage.rglob('*')):
            if '__pycache__' in path.parts or path.suffix == '.pyc':
                continue
            rel = path.relative_to(stage).as_posix()
            ti = tf.gettarinfo(str(path), arcname=f'{top_name}/{rel}')
            if rel.endswith('.sh') or rel.endswith('.sbatch'):
                ti.mode = 0o755
            elif path.is_file():
                ti.mode = 0o644
            if path.is_file():
                with path.open('rb') as fh:
                    tf.addfile(ti, fh)
            else:
                tf.addfile(ti)


def run(out: Path, roster: Path = ROSTER_V3, top_name: str = 'slot_v2_md_engaging_v3', post_stage=None) -> Path:
    for req_path in (PARENT_CKPT, ANCHOR_W256, ANCHOR_V1, roster, DEV_POOL_MD, COMP_TEAMS_MD, OWN_TEAM_MD, DEX_MD):
        require(req_path.is_file(), f'Required input missing: {req_path}')

    out = fresh_output(out)
    stage = out / top_name
    stage.mkdir(parents=True)

    py_files = copy_python_closure(stage)
    for rel in py_files:
        py_compile.compile(str(stage / rel), doraise=True)

    (stage / 'data').mkdir(parents=True, exist_ok=True)
    shutil.copy2(PARENT_CKPT, stage / 'data/parent_md_tranche_v2_5m_seed0.pt')
    shutil.copy2(ANCHOR_W256, stage / 'data/anchor_w256_10m.pt')
    shutil.copy2(ANCHOR_V1, stage / 'data/anchor_md_v1_5m.pt')
    shutil.copy2(roster, stage / 'data/roster_md.json')
    shutil.copy2(DEV_POOL_MD, stage / 'data/md_dev_pool_v1.json')
    shutil.copy2(COMP_TEAMS_MD, stage / 'data/md_competitive_teams.json')
    shutil.copy2(OWN_TEAM_MD, stage / 'data/reg_md_team.txt')
    shutil.copy2(DEX_MD, stage / 'data/showdown_dex_fa76963.json')

    make_configs(stage)
    write_text_lf(
        stage / 'requirements-linux.txt',
        'pikapro==0.3.0\nnumpy>=1.26,<3\nscipy>=1.13\npsutil>=5.9\ntorch>=2.4\ncertifi\npytest\n',
    )
    write_text_lf(stage / 'scripts/setup_engaging_env.sh', SETUP_ENGAGING_SH)
    write_text_lf(stage / 'scripts/verify_md_cluster_env.py', VERIFY_MD_CLUSTER_V3_PY)
    py_compile.compile(str(stage / 'scripts/verify_md_cluster_env.py'), doraise=True)
    write_text_lf(stage / 'slurm/train_slot_v2_md_v3.sbatch', ENGAGING_MD_V3_SBATCH)
    write_text_lf(stage / 'slurm/eval_best_teams_md.sbatch', EVAL_BEST_TEAMS_SBATCH)
    write_text_lf(stage / 'CLUSTER_AGENT_README.md', readme_for(roster, top_name))

    if post_stage is not None:
        post_stage(stage)  # e.g. scripts/selfplay_md_engaging_package_continue.py retargets the parent
    checksums: dict[str, str] = {}
    for path in sorted(stage.rglob('*')):
        if path.is_file() and '__pycache__' not in path.parts and path.suffix != '.pyc':
            checksums[path.relative_to(stage).as_posix()] = file_hash(path)
    write_json(stage / 'CHECKSUMS.json', checksums)

    tar_path = out / f'{top_name}.tar.gz'
    build_tarball(stage, tar_path, top_name)
    tar_sha = file_hash(tar_path)
    tar_mb = round(tar_path.stat().st_size / (1024 * 1024), 2)

    manifest = {
        'schema': 'engaging-md-bundle-v3',
        'regulation': REGULATION.code,
        'bundle_tarball': str(tar_path),
        'bundle_sha256': tar_sha,
        'bundle_size_mb': tar_mb,
        'pikapro_wheel': 'pikapro==0.3.0 (PyPI, no Rust compile)',
        'files_packaged': len(checksums),
        'python_closure_files': len(py_files),
        'parent_checkpoint': binding(PARENT_CKPT),
        'pinned_anchors': [binding(ANCHOR_W256), binding(ANCHOR_V1)],
        'roster_md': binding(roster),
        'dev_pool_md': binding(DEV_POOL_MD),
        'competitive_teams_md': binding(COMP_TEAMS_MD),
    }
    write_json(out / 'bundle_manifest.json', manifest)
    print(f'BUILT {tar_path} ({tar_mb:.2f} MB, {len(checksums)} files, sha256={tar_sha})', flush=True)
    return tar_path


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=ROOT / 'tmp/md-engaging-bundle-03',
                    help='New output directory (must not exist)')
    ap.add_argument('--name', default='slot_v2_md_engaging_v3',
                    help='top-level folder and tarball name; use a new one so extraction never overwrites a finished run')
    ap.add_argument('--roster', type=Path, default=ROSTER_V3, help='training roster JSON (build_md_v3_datasets.py output)')
    args = ap.parse_args()
    run(args.out, args.roster.resolve(), args.name)
