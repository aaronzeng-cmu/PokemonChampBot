"""Build the self-contained MIT Engaging Regulation M-D v2 training bundle (official pikapro==0.3.0, NO Rust build!).

Produces `tmp/md-engaging-bundle-02/slot_v2_md_engaging_v2.tar.gz`, containing:
  1. Complete Python training closure (`scripts/selfplay_slot_v2_train.py` with CPU+GPU cold-restart fix
     & cumulative inherited_games chaining, `config/regulation.py` at MD, `src/doubles/selfplay/*`)
  2. Official PyPI `pikapro==0.3.0` pinned in `requirements-linux.txt` (pre-built manylinux_2_28_x86_64 wheel
     with native Reg M-D, Showdown fa76963, Special Order, Commander redirect, Flash Fire permanent boost,
     Stalwart through Substitute, Toxic Boost, Greninja-Bond — ZERO Rust compilation!)
  3. Promoted 15.73M-game M-D parent checkpoint `data/parent_md_tranche_5m_seed0.pt` (5.24M M-D tranche,
     +65.9 Elo over frozen zero-shot M-C) for `--transfer-from` (advancing 15.73M -> 20.97M cumulative)
  4. Expanded `data/roster_md_v2.json` — 1,414 pikapro-0.3.0-validated teams (`921` carryover + `493` real
     competitive Reg M-D teams across `363` unique real M-D families covering `154` unique species; 6x v1
     M-D family diversity; 100% disjoint from `md_dev_pool_v1.json` AND the sealed 60-family `md_final_panel_v1.json`)
  5. Training configs:
     - `configs/md_tranche_v2_5m_85md.json` (default: 5.24M games, `md_team_sample_prob=0.85` -> 97.75% games have real M-D)
     - `configs/md_tranche_v2_5m_100md.json` (100% pure real M-D teams, `md_team_sample_prob=1.0`, 363 real M-D families)
     - `configs/md_smoke_v2_transfer.json` (128-game smoke + cold-restart determinism gate)
  6. `scripts/setup_engaging_env.sh`, `scripts/verify_md_cluster_env.py`, `slurm/train_slot_v2_md_v2.sbatch`,
     `CHECKSUMS.json`, and `CLUSTER_AGENT_README.md`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import py_compile
import shutil
import tarfile
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.doubles.selfplay.campaign_preparation import binding, fresh_output  # noqa: E402
from src.doubles.selfplay.provenance import file_hash, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402
from src.doubles.selfplay.validation_sources import import_closure  # noqa: E402

TRAIN_ROOTS = (
    'scripts/selfplay_slot_v2_train.py',
    'src/doubles/selfplay/md_channel_session.py',
)

PARENT_CKPT = ROOT / 'cluster_artifacts/md_tranche_5m_seed0/final.pt'
ROSTER_V2 = ROOT / 'data/reg_md/md_train_roster_v2.json'
DEV_POOL_MD = ROOT / 'data/reg_md/md_dev_pool_v1.json'
DEX_MD = ROOT / 'data/reg_md/showdown_dex_fa76963.json'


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
echo "[setup] DONE (no Rust build needed — pikapro 0.3.0 wheel installed directly from PyPI!)."
echo "[setup] Next step: python -u scripts/verify_md_cluster_env.py"
"""


VERIFY_MD_CLUSTER_PY = '''"""Verify the Regulation M-D v2 cluster bundle, pikapro==0.3.0 mechanics, 1,414-team roster, and cold-restart determinism."""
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
from src.doubles.selfplay.native_slot_policy import SlotObservation  # noqa: E402
from src.doubles.selfplay.native_slot_policy_v2 import NativeSlotPolicyV2  # noqa: E402
from src.doubles.selfplay.pikapro_env import FORMAT, load_pikapro  # noqa: E402
from src.doubles.selfplay.provenance import file_hash  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402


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

    require(REGULATION.code == 'MD' and REGULATION.doubles_format == 'gen9championsvgc2026regmd',
            f'Unexpected regulation switch: {REGULATION}')
    ver = str(getattr(pk, '__version__', ''))
    require(ver.startswith('0.3.'), f'Expected official pikapro 0.3.x wheel, got {ver}')

    for fmt in ('gen9championsvgc2026regmd', 'gen9championsvgc2026regmdbo3', 'gen9championsbssregmd'):
        cs = ChannelSession(fmt, masks='joint', username='p1')
        require(cs.format in ('championsvgc', 'championsbss'), f'Unexpected ChannelSession preset for {fmt}: {cs.format}')

    roster = json.loads((ROOT / 'data/roster_md_v2.json').read_text(encoding='utf-8'))
    dev_pool = json.loads((ROOT / 'data/md_dev_pool_v1.json').read_text(encoding='utf-8'))

    bad_roster = []
    for idx, packed in enumerate(roster['packed_teams']):
        probs = pk.validate(packed, FORMAT)
        if probs:
            bad_roster.append((idx, probs[:2]))
    require(not bad_roster, f'pikapro 0.3.0 rejected {len(bad_roster)} roster_md_v2 teams: {bad_roster[:5]}')

    bad_dev = []
    for t in dev_pool['teams']:
        probs = pk.validate(t['packed_team'], FORMAT)
        if probs:
            bad_dev.append((t['team_id'], probs[:2]))
    require(not bad_dev, f'pikapro 0.3.0 rejected {len(bad_dev)} dev teams: {bad_dev[:5]}')

    team_dozo = (
        "Dondozo @ Leftovers\\nAbility: Unaware\\nLevel: 50\\nEVs: 32 HP / 32 Atk / 2 Def\\nAdamant Nature\\n"
        "- Order Up\\n- Wave Crash\\n- Protect\\n- Substitute\\n\\n"
        "Tatsugiri @ Choice Scarf\\nAbility: Commander\\nLevel: 50\\nEVs: 32 SpA / 32 Spe / 2 HP\\nTimid Nature\\n"
        "- Muddy Water\\n- Draco Meteor\\n- Icy Wind\\n- Protect\\n\\n"
        "Heatran @ Heatranite\\nAbility: Flash Fire\\nLevel: 50\\nEVs: 32 HP / 32 SpA / 2 Spe\\nModest Nature\\n"
        "- Flamethrower\\n- Magma Storm\\n- Flash Cannon\\n- Protect\\n\\n"
        "Latias @ Latiasite\\nAbility: Levitate\\nLevel: 50\\nEVs: 32 HP / 32 Spe / 2 Def\\nTimid Nature\\n"
        "- Mist Ball\\n- Tailwind\\n- Recover\\n- Protect\\n\\n"
        "Regidrago @ Choice Specs\\nAbility: Dragon's Maw\\nLevel: 50\\nEVs: 32 SpA / 32 Spe / 2 HP\\nModest Nature\\n"
        "- Dragon Energy\\n- Draco Meteor\\n- Earth Power\\n- Protect\\n\\n"
        "Archaludon @ Assault Vest\\nAbility: Stalwart\\nLevel: 50\\nEVs: 32 HP / 32 SpA / 2 SpD\\nModest Nature\\n"
        "- Flash Cannon\\n- Draco Meteor\\n- Electro Shot\\n- Dark Pulse\\n"
    )
    team_foe = (
        "Archaludon @ Assault Vest\\nAbility: Stalwart\\nLevel: 50\\nEVs: 32 HP / 32 SpA / 2 SpD\\nModest Nature\\n"
        "- Flash Cannon\\n- Draco Meteor\\n- Thunderbolt\\n- Dark Pulse\\n\\n"
        "Incineroar @ Sitrus Berry\\nAbility: Intimidate\\nLevel: 50\\nEVs: 32 HP / 32 SpD / 2 Def\\nCareful Nature\\n"
        "- Flare Blitz\\n- Taunt\\n- Parting Shot\\n- Protect\\n\\n"
        "Heatran @ Heatranite\\nAbility: Flash Fire\\nLevel: 50\\nEVs: 32 HP / 32 SpA / 2 Spe\\nModest Nature\\n"
        "- Flamethrower\\n- Will-O-Wisp\\n- Earth Power\\n- Protect\\n\\n"
        "Garchomp @ Life Orb\\nAbility: Rough Skin\\nLevel: 50\\nEVs: 32 Atk / 32 Spe / 2 HP\\nJolly Nature\\n"
        "- Rock Slide\\n- Earthquake\\n- Dragon Claw\\n- Protect\\n\\n"
        "Latios @ Latiosite\\nAbility: Levitate\\nLevel: 50\\nEVs: 32 SpA / 32 Spe / 2 HP\\nTimid Nature\\n"
        "- Luster Purge\\n- Draco Meteor\\n- Ice Beam\\n- Protect\\n\\n"
        "Whimsicott @ Focus Sash\\nAbility: Prankster\\nLevel: 50\\nEVs: 32 HP / 32 Spe / 2 SpD\\nTimid Nature\\n"
        "- Moonblast\\n- Tailwind\\n- Substitute\\n- Protect\\n"
    )
    require(pk.validate(team_dozo, FORMAT) == [], f'team_dozo invalid: {pk.validate(team_dozo, FORMAT)}')
    require(pk.validate(team_foe, FORMAT) == [], f'team_foe invalid: {pk.validate(team_foe, FORMAT)}')

    # Commander targeting redirect + Order Up boost
    b = pk.Battle(FORMAT, [team_dozo, team_foe], seed=101)
    b.submit(0, 'team 1234'); b.submit(1, 'team 1234')
    b.submit(0, 'move 1 +1, pass'); b.submit(1, 'move 3 +2, move 4')
    log_text = '\\n'.join(b.log())
    require('|-activate|p1b: Tatsugiri|ability: Commander|[of] p1a: Dondozo' in log_text, 'Commander did not activate')
    require('|-damage|p1a: Dondozo|' in log_text, f'Commander redirect failed:\\n{log_text}')
    require('|-boost|p1a: Dondozo|atk|1' in log_text, f'Order Up boost missing:\\n{log_text}')

    # Stalwart bypasses Substitute
    b2 = pk.Battle(FORMAT, [team_dozo, team_foe], seed=203)
    b2.submit(0, 'team 6345'); b2.submit(1, 'team 6213')
    b2.submit(0, 'move 1 +1, move 4'); b2.submit(1, 'move 3, move 4')
    st_log = '\\n'.join(b2.log())
    require('|-start|p2a: Whimsicott|Substitute' in st_log, 'Whimsicott did not set Substitute')
    whim_dmg = [ln for ln in b2.log() if ln.startswith('|-damage|p2a: Whimsicott|')]
    require(len(whim_dmg) >= 2 and '|-end|p2a: Whimsicott|Substitute' not in st_log, f'Stalwart bypass failed:\\n{st_log}')

    # Flash Fire persists after Mega Evolution
    def _heatran_mega_dmg(trigger_ff: bool) -> int:
        bm = pk.Battle(FORMAT, [team_dozo, team_foe], seed=303)
        bm.submit(0, 'team 3412'); bm.submit(1, 'team 3214')
        if trigger_ff:
            bm.submit(0, 'move 3 +1, move 4'); bm.submit(1, 'move 1 +1, move 4')
        else:
            bm.submit(0, 'move 3 +1, move 4'); bm.submit(1, 'move 4, move 4')
        bm.submit(0, 'move 1 +2 mega, move 4'); bm.submit(1, 'move 4, move 3 +2')
        incin = next(p for p in bm.state().sides[1].team if 'Incineroar' in str(p.species))
        return int(incin.stats.hp) - int(incin.hp)

    dmg_no_ff = _heatran_mega_dmg(False)
    dmg_with_ff = _heatran_mega_dmg(True)
    require(dmg_with_ff > dmg_no_ff * 1.25 and dmg_no_ff > 0,
            f'Flash Fire persistence after Mega failed: no_ff={dmg_no_ff} vs with_ff={dmg_with_ff}')

    # 64-game native VecEnv stress test across real M-D v2 teams in CTS & OTS
    md_ids = roster['md_indices']
    all_teams = roster['packed_teams']
    rng = np.random.default_rng(20261203)
    pairs = []
    for i in range(32):
        t0 = all_teams[int(md_ids[(i * 11) % len(md_ids)])]
        t1 = all_teams[int(md_ids[(i * 11 + 19) % len(md_ids)])]
        pairs.append((t0, t1))

    stress_games = 0
    for ots in (False, True):
        env = VecEnv(FORMAT, n=len(pairs), teams=pairs, ots=ots,
                     threads=min(8, os.cpu_count() or 4), masks='joint', opponent='random',
                     reward='terminal', hp='percent', max_turns=200, spin_us=0)
        step = env.reset(seed=600 + int(ots))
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
        'pikapro_file': str(Path(pk.__file__).resolve()),
        'pikapro_version': ver,
        'validated_roster_teams': len(roster['packed_teams']),
        'validated_real_md_teams': int(roster['real_md_count']),
        'validated_real_md_families': int(roster['real_md_families']),
        'validated_dev_teams': len(dev_pool['teams']),
        'commander_redirect_verified': True,
        'stalwart_bypass_sub_verified': True,
        'flash_fire_mega_persist_verified': True,
        'flash_fire_mega_dmg_ratio': round(dmg_with_ff / max(dmg_no_ff, 1), 3),
        'stress_games_terminal': stress_games,
    }


def verify_transfer_cold_restart() -> dict:
    py = sys.executable
    cfg = ROOT / 'configs/md_smoke_v2_transfer.json'
    parent = ROOT / 'data/parent_md_tranche_5m_seed0.pt'
    with tempfile.TemporaryDirectory(prefix='md-v2-smoke-verify-') as tmpd:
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
        require(s_ctrl['cursor']['inherited_games'] == 15728640,
                f'Expected inherited_games=15728640, got {s_ctrl["cursor"]}')
        require(s_ctrl['cursor']['games'] == 128, f'Expected 128 smoke games, got {s_ctrl["cursor"]}')
        return {
            'smoke_transfer_cold_restart_passed': True,
            'inherited_games': s_ctrl['cursor']['inherited_games'],
            'md_smoke_games': s_ctrl['cursor']['games'],
            'model_sha256': s_ctrl['model_sha256'],
            'smoke_games_per_hour': round(s_ctrl['games_per_hour'], 1),
        }


def eval_vs_parent(ckpt_path: Path, *, games_per_pair: int = 2, threads: int = 8) -> dict:
    """Fast mirrored native M-D head-to-head of candidate checkpoint vs v2 parent (md_tranche_5m_seed0)."""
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
    base = _load(ROOT / 'data/parent_md_tranche_5m_seed0.pt')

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
        step = env.reset(seed=92000 + int(mode == 'ots'))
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
        'opponent': 'data/parent_md_tranche_5m_seed0.pt (promoted 15.73M M-D parent)',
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


ENGAGING_MD_V2_SBATCH = """#!/usr/bin/env bash
#SBATCH --job-name=pkmn-md-v2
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

RUN_NAME="${RUN_NAME:-md_tranche_v2_5m_85md_seed0}"
CONFIG="${CONFIG:-configs/md_tranche_v2_5m_85md.json}"
PARENT_CKPT="${PARENT_CKPT:-data/parent_md_tranche_5m_seed0.pt}"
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
  python -u scripts/selfplay_slot_v2_train.py \
    --resume-from "$RESUME_JSON" \
    --out "$OUT_DIR"
else
  echo "[sbatch] Starting Regulation M-D v2 tranche from: $PARENT_CKPT"
  python -u scripts/selfplay_slot_v2_train.py \
    --config "$CONFIG" \
    --transfer-from "$PARENT_CKPT" \
    --threads "$THREADS" \
    --seed-offset "$SEED_OFFSET" \
    --out "$OUT_DIR"
fi

STATUS="$(python -c "import json; print(json.load(open('${OUT_DIR}/summary.json'))['status'])")"
echo "[sbatch] Run status: ${STATUS}"
if [[ "$STATUS" == "wall_stopped" || "$STATUS" == "signal_stopped" ]]; then
  if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    echo "[sbatch] Requeuing unfinished Slurm job ${SLURM_JOB_ID}..."
    scontrol requeue "${SLURM_JOB_ID}"
  fi
fi
"""


CLUSTER_AGENT_README_V2 = """# MIT Engaging Cluster Runbook — Regulation M-D v2 Self-Play (`slot_v2_md_engaging_v2`)

This bundle is self-contained for a Linux GPU node on **MIT Engaging** (`ou_bcs_normal` / `mit_normal_gpu`, 1× A100 / L40S / H100 + 16 CPUs).

## What Changed vs v1 (Clean & Fast!)
1. **NO Rust build needed!** `requirements-linux.txt` pins official **`pikapro==0.3.0`** from PyPI (pre-built `manylinux_2_28_x86_64` wheel with native Reg M-D at Showdown `fa76963`, including `Special Order`, `Commander` redirect, permanent `Flash Fire`, `Stalwart` through Substitute, `Toxic Boost`, `Greninja-Bond`).
2. **6× wider real M-D competitive team diversity (`data/roster_md_v2.json`):** `1,414` validated teams (`921` carryover + **`493` real competitive Reg M-D teams across `363` unique families and `154` unique species** — 100% disjoint from `md_dev_pool_v1.json` AND the locally sealed 60-family `md_final_panel_v1.json`).
3. **Starts from promoted `data/parent_md_tranche_5m_seed0.pt`** (`15,728,640` cumulative games — `+65.9 Elo` over frozen M-C zero-shot parent), advancing **`15.73M -> 20.97M`** cumulative games (+5.24M M-D games).
4. **Two ready-to-run tranche configs:**
   - `configs/md_tranche_v2_5m_85md.json` (**Recommended default**): `md_team_sample_prob = 0.85` (**97.75%** of games contain real M-D teams, **72.25%** M-D vs M-D, plus 15% carryover replay against forgetting).
   - `configs/md_tranche_v2_5m_100md.json` (**100% pure M-D option**): `md_team_sample_prob = 1.0`, sampling exclusively from the 493 real competitive M-D teams (363 families).
5. **All 6 v1 defects fixed & pre-verified locally** (`scipy`, `psutil`, CPU+GPU cold-restart RNG fix, cumulative `inherited_games = 15,728,640`).

---

## Step-by-Step Execution Order

### Step 1 — Extract & Create Python Virtual Environment (takes ~60s, no Rust!)
```bash
tar -xzf slot_v2_md_engaging_v2.tar.gz
cd slot_v2_md_engaging_v2
bash scripts/setup_engaging_env.sh
```

### Step 2 — Mandatory Verification & Cold-Restart Gate (GPU or CPU node)
```bash
source .venv/bin/activate
python -u scripts/verify_md_cluster_env.py
```
Expect:
- `pikapro_version: "0.3.0"`
- `validated_roster_teams: 1414`, `validated_real_md_teams: 493`, `validated_real_md_families: 363`
- `commander_redirect_verified: true`, `stalwart_bypass_sub_verified: true`, `flash_fire_mega_persist_verified: true`
- `stress_games_terminal: 64`
- `smoke_transfer_cold_restart_passed: true`, `inherited_games: 15728640`, exact `model_sha256` match!

### Step 3 — Launch Full 5.24M M-D v2 Tranche (15.73M -> 20.97M cumulative)
Default **85% real M-D / 15% carryover** (recommended):
```bash
sbatch slurm/train_slot_v2_md_v2.sbatch
```
Or **100% pure real M-D teams**:
```bash
RUN_NAME=md_tranche_v2_5m_100md_seed0 CONFIG=configs/md_tranche_v2_5m_100md.json sbatch slurm/train_slot_v2_md_v2.sbatch
```
*(11h on 1× A100 @ ~457k games/hr; ~5–6h on L40S/H100; `--requeue` + `--signal=B:TERM@240` resumes seamlessly if wall-stopped.)*

### Step 4 — Quick Native Sanity Check vs Promoted Parent
```bash
python -u scripts/verify_md_cluster_env.py --eval-checkpoint runs/md_tranche_v2_5m_85md_seed0/final.pt
```

### Step 5 — Copy Back for Authoritative Local Showdown `fa76963` Final Confirmation (60-family sealed panel!)
Copy back:
- `runs/<RUN_NAME>/final.pt`
- `runs/<RUN_NAME>/summary.json`
- `runs/<RUN_NAME>/metrics.jsonl`
- `runs/<RUN_NAME>/checkpoints/`
"""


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
        'schema': 'slot-v2-md-transfer-v2',
        'width': 256,
        'cond_dim': 64,
        'threads': 16,
        'device': 'cuda',
        'critic_warmup_rounds': 2,
        'ppo_epochs': 3,
        'ppo_minibatch': 512,
        'ppo_lr': 1.2e-4,
        'ppo_lr_min': 1.5e-5,
        'clip_ratio': 0.2,
        'value_coef': 0.5,
        'entropy_coef_start': 0.008,
        'entropy_coef_end': 0.001,
        'target_kl': 0.03,
        'max_grad_norm': 0.5,
        'gamma': 0.99,
        'gae_lambda': 0.95,
        'snapshot_every': 64,
        'max_snapshots': 32,
        'checkpoint_every': 128,
        'eval_checkpoint_every': 1024,
        'max_wall_seconds': 82800,
        'wall_safety_margin_seconds': 180,
        'roster_path': 'data/roster_md_v2.json',
        'imitation_checkpoint': None,
        'regulation': 'MD',
    }
    configs = {
        'configs/md_smoke_v2_transfer.json': {
            **base,
            'seed': 2026120301,
            'threads': 4,
            'critic_warmup_rounds': 1,
            'ppo_rounds': 2,
            'games_per_round': 64,
            'ppo_minibatch': 256,
            'snapshot_every': 1,
            'checkpoint_every': 1,
            'eval_checkpoint_every': 1,
            'md_team_sample_prob': 0.85,
        },
        'configs/md_tranche_v2_5m_85md.json': {
            **base,
            'seed': 2026120310,
            'ppo_rounds': 20480,
            'games_per_round': 256,
            'md_team_sample_prob': 0.85,
        },
        'configs/md_tranche_v2_5m_100md.json': {
            **base,
            'seed': 2026120320,
            'ppo_rounds': 20480,
            'games_per_round': 256,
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


def run(out: Path) -> Path:
    for req_path in (PARENT_CKPT, ROSTER_V2, DEV_POOL_MD, DEX_MD):
        require(req_path.is_file(), f'Required input missing: {req_path}')

    out = fresh_output(out)
    top_name = 'slot_v2_md_engaging_v2'
    stage = out / top_name
    stage.mkdir(parents=True)

    py_files = copy_python_closure(stage)
    for rel in py_files:
        py_compile.compile(str(stage / rel), doraise=True)

    (stage / 'data').mkdir(parents=True, exist_ok=True)
    shutil.copy2(PARENT_CKPT, stage / 'data/parent_md_tranche_5m_seed0.pt')
    shutil.copy2(ROSTER_V2, stage / 'data/roster_md_v2.json')
    shutil.copy2(DEV_POOL_MD, stage / 'data/md_dev_pool_v1.json')
    shutil.copy2(DEX_MD, stage / 'data/showdown_dex_fa76963.json')

    make_configs(stage)
    write_text_lf(
        stage / 'requirements-linux.txt',
        'pikapro==0.3.0\nnumpy>=1.26,<3\nscipy>=1.13\npsutil>=5.9\ntorch>=2.4\ncertifi\npytest\n',
    )
    write_text_lf(stage / 'scripts/setup_engaging_env.sh', SETUP_ENGAGING_SH)
    write_text_lf(stage / 'scripts/verify_md_cluster_env.py', VERIFY_MD_CLUSTER_PY)
    py_compile.compile(str(stage / 'scripts/verify_md_cluster_env.py'), doraise=True)
    write_text_lf(stage / 'slurm/train_slot_v2_md_v2.sbatch', ENGAGING_MD_V2_SBATCH)
    write_text_lf(stage / 'CLUSTER_AGENT_README.md', CLUSTER_AGENT_README_V2)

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
        'schema': 'engaging-md-bundle-v2',
        'bundle_tarball': str(tar_path),
        'bundle_sha256': tar_sha,
        'bundle_size_mb': tar_mb,
        'pikapro_wheel': 'pikapro==0.3.0 (PyPI, no Rust compile)',
        'files_packaged': len(checksums),
        'python_closure_files': len(py_files),
        'parent_checkpoint': binding(PARENT_CKPT),
        'roster_md_v2': binding(ROSTER_V2),
        'dev_pool_md': binding(DEV_POOL_MD),
    }
    write_json(out / 'bundle_manifest.json', manifest)
    print(f'BUILT {tar_path} ({tar_mb:.2f} MB, {len(checksums)} files, sha256={tar_sha})', flush=True)
    return tar_path


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=ROOT / 'tmp/md-engaging-bundle-02')
    args = ap.parse_args()
    run(args.out)
