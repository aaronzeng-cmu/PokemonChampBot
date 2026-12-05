"""Build the self-contained MIT Engaging Regulation M-D pikapro + transfer training package.

Produces `tmp/md-engaging-bundle-01/slot_v2_md_engaging_v1.tar.gz`, containing:
  1. Complete Python training & evaluation closure (`scripts/selfplay_slot_v2_train.py`,
     `config/regulation.py` at MD, `src/doubles/selfplay/*`, `scripts/fetch_md_competitive_teams.py`)
  2. Pre-patched, pre-datagened MIT `pikapro` Regulation M-D Rust workspace (`pikapro-md-source/`,
     generated from Showdown `0.11.11+fa76963` with Switch 1.3.0 Commander targeting redirect,
     permanent Flash Fire boost, Stalwart through Substitute, and Reg M-D VGC/BSS formats) +
     audit diff (`patches/pikapro-md-code.patch`)
  3. Frozen M-C parent checkpoint `data/parent_w256_10m_seed0.pt` (10,485,760 games) for `--transfer-from`
  4. Validated 985-team M-D training roster `data/roster_md_v1.json` (921 carryover + 64 live real M-D
     competitive teams, dev-pool disjoint, stratified 50/50 sampling indices) + 24-team `data/md_dev_pool_v1.json`
  5. Linux setup, Rust/maturin wheel build, M-D native verification + cold-restart proof, Slurm sbatch,
     transfer configs (128-game smoke, 262,144-game pilot, 5,242,880-game tranche), and `CLUSTER_AGENT_README.md`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import py_compile
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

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
    'scripts/fetch_md_competitive_teams.py',
)

PIKAPRO_SRC = ROOT / 'tmp/pikapro-md-fork'
PARENT_CKPT = ROOT / 'cluster_artifacts/w256_10m_seed0/final.pt'
ROSTER_MD = ROOT / 'data/reg_md/md_train_roster_v1.json'
DEV_POOL_MD = ROOT / 'data/reg_md/md_dev_pool_v1.json'
DEX_MD = ROOT / 'data/reg_md/showdown_dex_fa76963.json'
COMP_TEAMS_MD = ROOT / 'data/reg_md/md_competitive_teams.json'

SKIP_PIKAPRO_PARTS = frozenset({'.git', 'node_modules', 'target'})
SKIP_PIKAPRO_REL_PREFIXES = (
    'crates/pikapro-conformance/fixtures',
    'crates/pikapro-server/tests/transcripts',
)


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
import sys, torch, numpy
print(f"[setup] python={sys.version.split()[0]} numpy={numpy.__version__} torch={torch.__version__} cuda_available={torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"[setup] gpu={torch.cuda.get_device_name(0)} count={torch.cuda.device_count()}")
PY
echo "[setup] DONE. Next step: bash scripts/build_pikapro_md_linux.sh"
"""


BUILD_PIKAPRO_SH = """#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

VENV_DIR="${VENV_DIR:-$ROOT/.venv}"
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
  echo "ERROR: $VENV_DIR not found. Run 'bash scripts/setup_engaging_env.sh' first." >&2
  exit 1
fi
# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

export CARGO_HOME="${CARGO_HOME:-$ROOT/.cargo-home}"
export RUSTUP_HOME="${RUSTUP_HOME:-$ROOT/.rustup-home}"
export PATH="$CARGO_HOME/bin:$PATH"

# Install user-space rustup inside project root (no root, no shell rc edits) if rustc is absent or below 1.88.
NEED_RUSTUP=0
if ! command -v rustc >/dev/null 2>&1 || ! command -v cargo >/dev/null 2>&1; then
  NEED_RUSTUP=1
else
  VER="$(rustc --version | awk '{print $2}')"
  MAJ="${VER%%.*}"
  REST="${VER#*.}"
  MIN="${REST%%.*}"
  if (( MAJ < 1 || (MAJ == 1 && MIN < 88) )); then
    NEED_RUSTUP=1
  fi
fi

if (( NEED_RUSTUP == 1 )); then
  echo "[build] Installing project-local rustup toolchain (1.94.1 per rust-toolchain.toml)..."
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path --profile minimal --default-toolchain 1.94.1
  export PATH="$CARGO_HOME/bin:$PATH"
fi

echo "[build] rustc: $(rustc --version)"
echo "[build] cargo: $(cargo --version)"
echo "[build] maturin: $(maturin --version)"

SRC="$ROOT/pikapro-md-source"
echo "[build] Running targeted Rust M-D workspace unit tests..."
cargo test --manifest-path "$SRC/Cargo.toml" \
  -p pikapro-data \
  -p pikapro-validate \
  -p pikapro-protocol \
  -p pikapro --lib

echo "[build] Building Linux pikapro M-D wheel (profile=release-py, panic=unwind, abi3-py310)..."
mkdir -p "$ROOT/wheels"
rm -f "$ROOT"/wheels/pikapro-*.whl
# Intentionally omit --release so [tool.maturin] uses profile = "release-py" (optimized + panic=unwind).
maturin build -m "$SRC/crates/pikapro-py/Cargo.toml" --interpreter "$VENV_DIR/bin/python" -o "$ROOT/wheels"

WHEEL="$(ls -1 "$ROOT"/wheels/pikapro-*.whl | head -n 1)"
if [[ ! -f "$WHEEL" ]]; then
  echo "ERROR: Built wheel not found in $ROOT/wheels" >&2
  exit 1
fi

echo "[build] Installing built M-D wheel into $VENV_DIR: $WHEEL"
python -m pip install --force-reinstall --no-deps "$WHEEL"

python - "$WHEEL" "$ROOT/wheels/WHEEL_PROVENANCE.json" <<'PY'
import hashlib, json, subprocess, sys
from pathlib import Path
import pikapro

wheel = Path(sys.argv[1])
out = Path(sys.argv[2])
sha = hashlib.sha256(wheel.read_bytes()).hexdigest()
rustc = subprocess.check_output(['rustc', '--version'], text=True).strip()
prov = {
    'wheel_file': wheel.name,
    'wheel_sha256': sha,
    'pikapro_version': getattr(pikapro, '__version__', 'unknown'),
    'pikapro_file': str(Path(pikapro.__file__).resolve()),
    'showdown_datagen_commit': 'fa76963dc18f29769c412915476caec2864aff5a',
    'rustc': rustc,
}
out.write_text(json.dumps(prov, indent=2) + '\\n', encoding='utf-8')
print(json.dumps(prov, indent=2))
PY

echo "[build] DONE. Next step: python -u scripts/verify_md_cluster_env.py"
"""


VERIFY_MD_ENV_PY = r'''"""Verify the MIT Engaging Regulation M-D pikapro build, Switch 1.3.0 mechanics, and transfer determinism.

Usage:
  1. Pre-training gate (after build_pikapro_md_linux.sh):
       python -u scripts/verify_md_cluster_env.py
  2. Fast mechanics-only check (skip 2-round transfer smoke):
       python -u scripts/verify_md_cluster_env.py --skip-smoke
  3. Post-pilot / post-tranche mirrored native M-D head-to-head eval vs frozen zero-shot parent:
       python -u scripts/verify_md_cluster_env.py --eval-checkpoint runs/md_pilot_262k/final.pt
"""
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

    # 1. Verify ChannelSession accepts both Reg M-D VGC and Reg M-D BSS formats
    for fmt in ('gen9championsvgc2026regmd', 'gen9championsvgc2026regmdbo3', 'gen9championsbssregmd'):
        cs = ChannelSession(fmt, masks='joint', username='p1')
        require(cs.format in ('championsvgc', 'championsbss'), f'Unexpected ChannelSession preset for {fmt}: {cs.format}')

    # 2. Validate ALL 985 training roster teams and ALL 24 M-D dev pool teams under engine preset FORMAT ('championsvgc' -> gen9championsvgc2026regmd)
    roster = json.loads((ROOT / 'data/roster_md_v1.json').read_text(encoding='utf-8'))
    dev_pool = json.loads((ROOT / 'data/md_dev_pool_v1.json').read_text(encoding='utf-8'))
    bad_roster = []
    for idx, packed in enumerate(roster['packed_teams']):
        probs = pk.validate(packed, FORMAT)
        if probs:
            bad_roster.append((idx, probs[:2]))
    require(not bad_roster, f'Native pikapro rejected {len(bad_roster)} roster teams: {bad_roster[:5]}')

    bad_dev = []
    for t in dev_pool['teams']:
        probs = pk.validate(t['packed_team'], FORMAT)
        if probs:
            bad_dev.append((t['team_id'], probs[:2]))
    require(not bad_dev, f'Native pikapro rejected {len(bad_dev)} dev teams: {bad_dev[:5]}')

    # 3. Champions 1.3.0 Commander + targeting redirect (foe targeting commanding Tatsugiri hits Dondozo!)
    team_dozo = (
        "Dondozo @ Leftovers\nAbility: Unaware\nLevel: 50\nEVs: 32 HP / 32 Atk / 2 Def\nAdamant Nature\n"
        "- Order Up\n- Wave Crash\n- Protect\n- Substitute\n\n"
        "Tatsugiri @ Choice Scarf\nAbility: Commander\nLevel: 50\nEVs: 32 SpA / 32 Spe / 2 HP\nTimid Nature\n"
        "- Muddy Water\n- Draco Meteor\n- Icy Wind\n- Protect\n\n"
        "Heatran @ Heatranite\nAbility: Flash Fire\nLevel: 50\nEVs: 32 HP / 32 SpA / 2 Spe\nModest Nature\n"
        "- Flamethrower\n- Magma Storm\n- Flash Cannon\n- Protect\n\n"
        "Latias @ Latiasite\nAbility: Levitate\nLevel: 50\nEVs: 32 HP / 32 Spe / 2 Def\nTimid Nature\n"
        "- Mist Ball\n- Tailwind\n- Recover\n- Protect\n\n"
        "Regidrago @ Choice Specs\nAbility: Dragon's Maw\nLevel: 50\nEVs: 32 SpA / 32 Spe / 2 HP\nModest Nature\n"
        "- Dragon Energy\n- Draco Meteor\n- Earth Power\n- Protect\n\n"
        "Archaludon @ Assault Vest\nAbility: Stalwart\nLevel: 50\nEVs: 32 HP / 32 SpA / 2 SpD\nModest Nature\n"
        "- Flash Cannon\n- Draco Meteor\n- Electro Shot\n- Dark Pulse\n"
    )
    team_foe = (
        "Archaludon @ Assault Vest\nAbility: Stalwart\nLevel: 50\nEVs: 32 HP / 32 SpA / 2 SpD\nModest Nature\n"
        "- Flash Cannon\n- Draco Meteor\n- Thunderbolt\n- Dark Pulse\n\n"
        "Incineroar @ Sitrus Berry\nAbility: Intimidate\nLevel: 50\nEVs: 32 HP / 32 SpD / 2 Def\nCareful Nature\n"
        "- Flare Blitz\n- Taunt\n- Parting Shot\n- Protect\n\n"
        "Heatran @ Heatranite\nAbility: Flash Fire\nLevel: 50\nEVs: 32 HP / 32 SpA / 2 Spe\nModest Nature\n"
        "- Flamethrower\n- Will-O-Wisp\n- Earth Power\n- Protect\n\n"
        "Garchomp @ Life Orb\nAbility: Rough Skin\nLevel: 50\nEVs: 32 Atk / 32 Spe / 2 HP\nJolly Nature\n"
        "- Rock Slide\n- Earthquake\n- Dragon Claw\n- Protect\n\n"
        "Latios @ Latiosite\nAbility: Levitate\nLevel: 50\nEVs: 32 SpA / 32 Spe / 2 HP\nTimid Nature\n"
        "- Luster Purge\n- Draco Meteor\n- Ice Beam\n- Protect\n\n"
        "Whimsicott @ Focus Sash\nAbility: Prankster\nLevel: 50\nEVs: 32 HP / 32 Spe / 2 SpD\nTimid Nature\n"
        "- Moonblast\n- Tailwind\n- Substitute\n- Protect\n"
    )
    require(pk.validate(team_dozo, FORMAT) == [], f'team_dozo invalid in Reg M-D: {pk.validate(team_dozo, FORMAT)}')
    require(pk.validate(team_foe, FORMAT) == [], f'team_foe invalid in Reg M-D: {pk.validate(team_foe, FORMAT)}')

    # 3a. Commander targeting redirect + Order Up boost
    b = pk.Battle(FORMAT, [team_dozo, team_foe], seed=101)
    b.submit(0, 'team 1234')
    b.submit(1, 'team 1234')
    # Dondozo (p1a) uses Order Up +1, Tatsugiri (p1b) is commanding (auto pass);
    # Archaludon (p2a) aims Thunderbolt at commanding Tatsugiri (+2), Incineroar (p2b) uses Protect.
    b.submit(0, 'move 1 +1, pass')
    b.submit(1, 'move 3 +2, move 4')
    log_text = '\n'.join(b.log())
    require('|-activate|p1b: Tatsugiri|ability: Commander|[of] p1a: Dondozo' in log_text,
            'Commander did not activate on turn 1')
    require('|-damage|p1a: Dondozo|' in log_text,
            f'Champions 1.3.0 Commander targeting redirect FAILED (Thunderbolt aimed at p1b did not hit p1a Dondozo):\n{log_text}')
    require('|-boost|p1a: Dondozo|atk|1' in log_text, f'Order Up Curly +Atk boost missing:\n{log_text}')

    # 3b. Stalwart bypasses Substitute in Champions 1.3.0
    b2 = pk.Battle(FORMAT, [team_dozo, team_foe], seed=203)
    b2.submit(0, 'team 6345')  # Archaludon (Stalwart) + Heatran
    b2.submit(1, 'team 6213')  # Whimsicott (faster -> sets Substitute) + Incineroar
    b2.submit(0, 'move 1 +1, move 4')  # Archaludon Flash Cannon -> Whimsicott (+1) after Whimsicott Substitutes
    b2.submit(1, 'move 3, move 4')     # Whimsicott Substitute, Incineroar Protect
    st_log = '\n'.join(b2.log())
    require('|-start|p2a: Whimsicott|Substitute' in st_log, f'Whimsicott did not set Substitute:\n{st_log}')
    require('|-end|p2a: Whimsicott|Substitute' not in st_log and '|-damage|p2a: Whimsicott|' in st_log,
            f'Stalwart did not hit through Substitute:\n{st_log}')
    whim_dmg = [ln for ln in b2.log() if ln.startswith('|-damage|p2a: Whimsicott|')]
    require(len(whim_dmg) >= 2, f'Expected direct damage bypassing Substitute, got {whim_dmg}\n{st_log}')

    # 3c. Flash Fire boost persists after Mega Evolution in Champions 1.3.0 (100%-acc Flamethrower)
    def _heatran_mega_dmg(trigger_ff: bool) -> int:
        bm = pk.Battle(FORMAT, [team_dozo, team_foe], seed=303)
        bm.submit(0, 'team 3412')  # Heatran (Flash Fire, Heatranite) + Latias
        bm.submit(1, 'team 3214')  # Heatran (Flamethrower) + Incineroar
        if trigger_ff:
            bm.submit(0, 'move 3 +1, move 4')      # p1a Heatran Flash Cannon p2a; p2a Heatran Flamethrower p1a -> triggers Flash Fire!
            bm.submit(1, 'move 1 +1, move 4')
        else:
            bm.submit(0, 'move 3 +1, move 4')
            bm.submit(1, 'move 4, move 4')
        # Turn 2: p1a Heatran Mega Evolves and uses 100%-acc Flamethrower on p2b Incineroar (+2)!
        bm.submit(0, 'move 1 +2 mega, move 4')
        bm.submit(1, 'move 4, move 3 +2')          # Incineroar Parting Shot Latias (blocked by Protect), takes Flamethrower
        incin = next(p for p in bm.state().sides[1].team if 'Incineroar' in str(p.species))
        return int(incin.stats.hp) - int(incin.hp)

    dmg_no_ff = _heatran_mega_dmg(False)
    dmg_with_ff = _heatran_mega_dmg(True)
    require(dmg_with_ff > dmg_no_ff * 1.25 and dmg_no_ff > 0,
            f'Champions 1.3.0 Flash Fire persistence after Mega FAILED: no_ff={dmg_no_ff} vs with_ff={dmg_with_ff}')

    # 4. 64-game native VecEnv stress test across real M-D teams (md_indices) + carryover in CTS & OTS
    md_ids = roster['md_indices']
    all_teams = roster['packed_teams']
    rng = np.random.default_rng(20261202)
    pairs = []
    for i in range(32):
        t0 = all_teams[int(md_ids[i % len(md_ids)])]
        t1 = all_teams[int(md_ids[(i + 7) % len(md_ids)])] if i < 16 else all_teams[int(rng.integers(len(all_teams)))]
        pairs.append((t0, t1))

    stress_games = 0
    for ots in (False, True):
        env = VecEnv(FORMAT, n=len(pairs), teams=pairs, ots=ots,
                     threads=min(8, os.cpu_count() or 4), masks='joint', opponent='random',
                     reward='terminal', hp='percent', max_turns=200, spin_us=0)
        step = env.reset(seed=500 + int(ots))
        ep0 = step.episode.copy()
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
        'pikapro_version': getattr(pk, '__version__', 'unknown'),
        'validated_roster_teams': len(roster['packed_teams']),
        'validated_dev_teams': len(dev_pool['teams']),
        'commander_redirect_verified': True,
        'stalwart_bypass_sub_verified': True,
        'flash_fire_mega_persist_verified': True,
        'flash_fire_mega_dmg_ratio': round(dmg_with_ff / max(dmg_no_ff, 1), 3),
        'stress_games_terminal': stress_games,
    }


def verify_transfer_cold_restart() -> dict:
    py = sys.executable
    cfg = ROOT / 'configs/md_smoke_transfer.json'
    parent = ROOT / 'data/parent_w256_10m_seed0.pt'
    with tempfile.TemporaryDirectory(prefix='md-smoke-verify-') as tmpd:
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
                raise RuntimeError(f'Smoke command failed:\nCMD: {cmd}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}')
        s_ctrl = json.loads((td / 'ctrl/summary.json').read_text(encoding='utf-8'))
        s_res = json.loads((td / 'resumed/summary.json').read_text(encoding='utf-8'))
        require(s_ctrl['model_sha256'] == s_res['model_sha256'],
                f'Cold restart model hash mismatch: {s_ctrl["model_sha256"]} vs {s_res["model_sha256"]}')
        require(s_ctrl['cursor'] == s_res['cursor'], f'Cursor mismatch: {s_ctrl["cursor"]} vs {s_res["cursor"]}')
        require(s_ctrl['cursor']['inherited_games'] == 10485760,
                f'Expected inherited_games=10485760, got {s_ctrl["cursor"]}')
        require(s_ctrl['cursor']['games'] == 128, f'Expected 128 M-D smoke games, got {s_ctrl["cursor"]}')
        return {
            'smoke_transfer_cold_restart_passed': True,
            'inherited_games': s_ctrl['cursor']['inherited_games'],
            'md_smoke_games': s_ctrl['cursor']['games'],
            'model_sha256': s_ctrl['model_sha256'],
            'smoke_games_per_hour': round(s_ctrl['games_per_hour'], 1),
        }


def eval_vs_parent(ckpt_path: Path, *, games_per_pair: int = 2, threads: int = 8) -> dict:
    """Fast mirrored native M-D head-to-head of candidate checkpoint vs frozen zero-shot parent."""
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
                for g in range(games_per_pair):
                    matchups.append((cohort, mode, t0, t1, 70000 + len(matchups)))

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
    base = _load(ROOT / 'data/parent_w256_10m_seed0.pt')

    # Mirrored: play each matchup twice swapping sides (cand=p1 vs base=p2, then base=p1 vs cand=p2)
    results_by_cohort = {'carryover': [], 'newcomer': []}
    for mode in ('cts', 'ots'):
        sub = [m for m in matchups if m[1] == mode]
        pairs = []
        cand_sides = []
        cohorts = []
        for cohort, _, t0, t1, _ in sub:
            pairs.append((t0, t1)); cand_sides.append(0); cohorts.append(cohort)
            pairs.append((t0, t1)); cand_sides.append(1); cohorts.append(cohort)
        cand_sides_arr = np.asarray(cand_sides, dtype=np.int64)
        env = VecEnv(FORMAT, n=len(pairs), teams=pairs, ots=(mode == 'ots'),
                     threads=threads, masks='joint', opponent='external',
                     reward='terminal', hp='percent', max_turns=200, spin_us=0)
        step = env.reset(seed=91000 + int(mode == 'ots'))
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
        'opponent': 'data/parent_w256_10m_seed0.pt (frozen zero-shot M-C parent)',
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
        res = eval_vs_parent(args.eval_checkpoint)
        print(json.dumps(res, indent=2), flush=True)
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


ENGAGING_MD_SBATCH = """#!/usr/bin/env bash
#SBATCH --job-name=pkmn-md-slotv2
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

RUN_NAME="${RUN_NAME:-md_pilot_262k_seed0}"
CONFIG="${CONFIG:-configs/md_pilot_262k.json}"
PARENT_CKPT="${PARENT_CKPT:-data/parent_w256_10m_seed0.pt}"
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
  echo "[sbatch] Starting Regulation M-D transfer fork from: $PARENT_CKPT"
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


CLUSTER_AGENT_README_MD = """# MIT Engaging Cluster Runbook — Regulation M-D `pikapro` + Transfer Self-Play (`slot_v2_md_engaging_v1`)

This bundle is completely self-contained for a Linux GPU node on **MIT Engaging** (`mit_normal_gpu` / `ou_bcs_normal`, 1× L40S or H100 + 16 CPUs).

## What Is Inside

1. **`pikapro-md-source/`** — Pre-patched MIT `pikapro-engine` (base `0bfff72d3b`) with **all Switch 1.3.0 / Regulation M-D patches applied AND all data/legality tables pre-generated from Showdown `0.11.11+fa76963`** (1,388 species, 851 moves, 319 abilities, 581 items):
   - Reg M-D VGC (`gen9championsvgc2026regmd`, `bo3`) and BSS (`gen9championsbssregmd`) formats
   - Champions 1.3.0 **Commander targeting redirect** (foe moves aimed at commanding Tatsugiri redirect to Dondozo)
   - Champions 1.3.0 **Flash Fire permanent boost** (persists through Mega Evolution & ability loss)
   - Champions 1.3.0 **Stalwart bypasses Substitute** (`infiltrates = true`)
   - Champions 1.3.0 dex/balance updates (all 32 new M-D species, 12 new items, 10 new moves, Rock Slide 95/20, Screech/Steel Wing/Metal Sound/Frost Breath 100%, Emboar Slack Off)
   - Audit patch preserved in `patches/pikapro-md-code.patch`.
2. **`data/parent_w256_10m_seed0.pt`** — Frozen 10,485,760-game M-C `NativeSlotPolicyV2` (`width=256, cond_dim=64`, 1.38M params) for `--transfer-from`.
3. **`data/roster_md_v1.json`** — **985 Showdown-validated Regulation M-D training teams** (`921` carryover M-C + `64` live Day-1 real M-D competitive teams from MetaVGC, Limitless VGC, and Pokepaste; 100% family-disjoint from `data/md_dev_pool_v1.json`). Training configs use `md_team_sample_prob: 0.50` so 75% of games feature real competitive M-D teams while keeping 100% of the 921-team carryover breadth active.
4. **`data/md_dev_pool_v1.json`** — 24 family-disjoint M-D dev teams (12 carryover + 12 M-D newcomer archetypes) for quick native head-to-head sanity checks against the frozen parent.

---

## Step-by-Step Execution Order

### Step 1 — Extract & Create Python Virtual Environment (login or compute node)
```bash
tar -xzf slot_v2_md_engaging_v1.tar.gz
cd slot_v2_md_engaging_v1
bash scripts/setup_engaging_env.sh
```

### Step 2 — Build & Install the Linux M-D `pikapro` Wheel (no sudo required)
Run on a compute node (or login node if allowed; takes ~2–4 minutes first build, installs user-space `rustup` `1.94.1` if `rustc` is absent):
```bash
bash scripts/build_pikapro_md_linux.sh
```
This runs Rust unit tests (`pikapro-data`, `pikapro-validate`, `pikapro-protocol`, `pikapro`), compiles `wheels/pikapro-*.whl` with `profile=release-py` (`panic=unwind`), installs it into `.venv`, and writes `wheels/WHEEL_PROVENANCE.json`.

### Step 3 — Mandatory Verification & Cold-Restart Gate (GPU node recommended)
```bash
source .venv/bin/activate
python -u scripts/verify_md_cluster_env.py
```
Verify **all** checks print cleanly before submitting training:
- `verified_files`: 100% `CHECKSUMS.json` match
- `validated_roster_teams == 985` & `validated_dev_teams == 24` under `gen9championsvgc2026regmd`
- `commander_redirect_verified: true`, `stalwart_bypass_sub_verified: true`, `flash_fire_mega_persist_verified: true`
- `stress_games_terminal == 64` (0 errors, 0 truncations)
- `smoke_transfer_cold_restart_passed: true`, `inherited_games == 10485760`, `md_smoke_games == 128`

### Step 4 — Stage 1 Pilot Run (262,144 M-D Games, ~35–45 min on 1× A100/L40S/H100 + 16 CPUs)
```bash
sbatch --partition=ou_bcs_normal --time=02:00:00 \
  --export=ALL,RUN_NAME=md_pilot_262k_seed0,CONFIG=configs/md_pilot_262k.json,THREADS=16 \
  slurm/engaging_md_train.sbatch
```
*(Adjust `--partition` / `--gres=gpu:a100:1` or `mit_normal_gpu` to match your available Engaging GPU queue.)*

When `runs/md_pilot_262k_seed0/final.pt` finishes, run the quick native M-D head-to-head check against the frozen zero-shot parent:
```bash
source .venv/bin/activate
python -u scripts/verify_md_cluster_env.py --eval-checkpoint runs/md_pilot_262k_seed0/final.pt
```
**STOP & REPORT PILOT RESULTS** (KL, vloss, entropy, throughput `games_per_hour`, and head-to-head win rate vs zero-shot parent on Carryover & Newcomer cohorts). Copy `runs/md_pilot_262k_seed0/{final.pt,summary.json,metrics.jsonl}` back for the authoritative Showdown `fa76963` dev evaluation before spending full tranche GPU hours.

### Step 5 — (Optional) Refresh Live M-D Teams Before Full 5.24M Tranche
If additional M-D tournaments or the VGCPastes `Champions M-D` tab have landed before Step 6, you can either supply an updated `data/roster_md_v2.json` from local or run `scripts/fetch_md_competitive_teams.py` (with Showdown Node checkout) and point `roster_path` in `configs/md_tranche_5m.json` to it.

### Step 6 — Stage 2 Full Regulation M-D Tranche (5,242,880 Games, ~10–12h on 1× A100/L40S/H100 + 16 CPUs)
```bash
sbatch --partition=ou_bcs_normal --time=24:00:00 \
  --export=ALL,RUN_NAME=md_tranche_5m_seed0,CONFIG=configs/md_tranche_5m.json,THREADS=16 \
  slurm/engaging_md_train.sbatch
```
- The sbatch script handles wall-time limits & `--requeue` automatically via `runs/<name>/latest/resume.json` (bit-exact resumption).
- Lightweight weights-only milestone checkpoints (`5.5 MB` each) are saved every 1,024 rounds (`262,144` games) under `runs/<name>/checkpoints/round-*.pt`.

---

## Artifacts to Copy Back to Local `cluster_artifacts/`

For each completed run (`md_pilot_262k_seed0`, `md_tranche_5m_seed0`):
1. `runs/<name>/final.pt` (~5.5 MB)
2. `runs/<name>/summary.json` & `runs/<name>/metrics.jsonl`
3. `runs/<name>/checkpoints/round-*.pt` (optional learning-curve milestones, 5.5 MB each)
4. `wheels/WHEEL_PROVENANCE.json` (plus `wheels/pikapro-*.whl` if archiving the Linux wheel)
"""


def _copy_pikapro_source(src_root: Path, dst_root: Path) -> int:
    copied = 0
    for p in sorted(src_root.rglob('*')):
        if not p.is_file():
            continue
        rel = p.relative_to(src_root)
        if any(part in SKIP_PIKAPRO_PARTS for part in rel.parts):
            continue
        rel_posix = rel.as_posix()
        if any(rel_posix.startswith(pref + '/') or rel_posix == pref for pref in SKIP_PIKAPRO_REL_PREFIXES):
            continue
        if rel_posix.endswith('.patch'):
            continue
        dst = dst_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)
        copied += 1
    return copied


def _export_code_patch(src_root: Path, dst_patch: Path) -> str:
    proc = subprocess.run(
        [
            'git', '-C', str(src_root), 'diff', '--',
            ':!crates/pikapro-data/src/*',
            ':!crates/pikapro-teams/src/*',
        ],
        capture_output=True,
        text=True,
        encoding='utf-8',
        check=True,
    )
    dst_patch.parent.mkdir(parents=True, exist_ok=True)
    dst_patch.write_text(proc.stdout, encoding='utf-8', newline='\n')
    return proc.stdout


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=ROOT / 'tmp/md-engaging-bundle-01')
    args = ap.parse_args()

    for req_path in (PIKAPRO_SRC, PARENT_CKPT, ROSTER_MD, DEV_POOL_MD, DEX_MD, COMP_TEAMS_MD):
        require(req_path.exists(), f'Missing required source input: {req_path}')

    # Confirm pikapro-data/src/champions.rs was regenerated from fa76963
    champ_rs_head = (PIKAPRO_SRC / 'crates/pikapro-data/src/champions.rs').read_text(encoding='utf-8')[:200]
    require('fa76963' in champ_rs_head, f'champions.rs not generated from fa76963: {champ_rs_head}')

    out = fresh_output(args.out)
    out.mkdir(parents=True)
    stage = out / 'stage'
    stage.mkdir()

    # 1. Python source closure
    py_files = sorted(import_closure(ROOT, TRAIN_ROOTS))
    for rel in py_files:
        dst = stage / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dst)
    for init_rel in (
        'config/__init__.py',
        'src/__init__.py',
        'src/doubles/__init__.py',
        'src/doubles/selfplay/__init__.py',
        'src/doubles/teams/__init__.py',
    ):
        src_init = ROOT / init_rel
        dst_init = stage / init_rel
        if src_init.exists() and not dst_init.exists():
            dst_init.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_init, dst_init)

    # 2. Pre-patched & pre-datagened pikapro-md-source + clean audit patch
    n_rust = _copy_pikapro_source(PIKAPRO_SRC, stage / 'pikapro-md-source')
    _export_code_patch(PIKAPRO_SRC, stage / 'patches/pikapro-md-code.patch')

    # 3. Data & frozen parent checkpoint
    (stage / 'data').mkdir()
    shutil.copy2(PARENT_CKPT, stage / 'data/parent_w256_10m_seed0.pt')
    shutil.copy2(ROSTER_MD, stage / 'data/roster_md_v1.json')
    shutil.copy2(DEV_POOL_MD, stage / 'data/md_dev_pool_v1.json')
    shutil.copy2(DEX_MD, stage / 'data/showdown_dex_fa76963.json')
    shutil.copy2(COMP_TEAMS_MD, stage / 'data/md_competitive_teams.json')

    # 4. Transfer training configs
    (stage / 'configs').mkdir()
    write_json(stage / 'configs/md_smoke_transfer.json', {
        'schema': 'slot-v2-md-transfer-v1',
        'regulation': 'MD',
        'seed': 2026120201,
        'width': 256,
        'cond_dim': 64,
        'threads': 8,
        'device': 'cuda',
        'critic_warmup_rounds': 1,
        'ppo_rounds': 2,
        'games_per_round': 64,
        'ppo_lr': 1.5e-4,
        'ppo_lr_min': 1.5e-5,
        'entropy_coef_start': 0.01,
        'entropy_coef_end': 0.002,
        'snapshot_every': 1,
        'max_snapshots': 8,
        'checkpoint_every': 1,
        'eval_checkpoint_every': 2,
        'max_wall_seconds': 600,
        'roster_path': 'data/roster_md_v1.json',
        'md_team_sample_prob': 0.5,
    })
    write_json(stage / 'configs/md_pilot_262k.json', {
        'schema': 'slot-v2-md-transfer-v1',
        'regulation': 'MD',
        'seed': 2026120210,
        'width': 256,
        'cond_dim': 64,
        'threads': 16,
        'device': 'cuda',
        'critic_warmup_rounds': 4,
        'ppo_rounds': 1024,
        'games_per_round': 256,
        'ppo_lr': 1.5e-4,
        'ppo_lr_min': 1.5e-5,
        'entropy_coef_start': 0.01,
        'entropy_coef_end': 0.002,
        'snapshot_every': 32,
        'max_snapshots': 24,
        'checkpoint_every': 64,
        'eval_checkpoint_every': 256,
        'max_wall_seconds': 14400,
        'roster_path': 'data/roster_md_v1.json',
        'md_team_sample_prob': 0.5,
    })
    write_json(stage / 'configs/md_tranche_5m.json', {
        'schema': 'slot-v2-md-transfer-v1',
        'regulation': 'MD',
        'seed': 2026120220,
        'width': 256,
        'cond_dim': 64,
        'threads': 16,
        'device': 'cuda',
        'critic_warmup_rounds': 4,
        'ppo_rounds': 20480,
        'games_per_round': 256,
        'ppo_lr': 1.5e-4,
        'ppo_lr_min': 1.5e-5,
        'entropy_coef_start': 0.01,
        'entropy_coef_end': 0.001,
        'snapshot_every': 64,
        'max_snapshots': 32,
        'checkpoint_every': 128,
        'eval_checkpoint_every': 1024,
        'max_wall_seconds': 82800,
        'roster_path': 'data/roster_md_v1.json',
        'md_team_sample_prob': 0.5,
    })

    # 5. Scripts, Slurm, README, requirements (strict LF line endings)
    (stage / 'slurm').mkdir()
    (stage / 'scripts').mkdir(exist_ok=True)
    (stage / 'scripts/setup_engaging_env.sh').write_text(SETUP_ENGAGING_SH, encoding='utf-8', newline='\n')
    (stage / 'scripts/build_pikapro_md_linux.sh').write_text(BUILD_PIKAPRO_SH, encoding='utf-8', newline='\n')
    (stage / 'scripts/verify_md_cluster_env.py').write_text(VERIFY_MD_ENV_PY, encoding='utf-8', newline='\n')
    (stage / 'slurm/engaging_md_train.sbatch').write_text(ENGAGING_MD_SBATCH, encoding='utf-8', newline='\n')
    (stage / 'CLUSTER_AGENT_README.md').write_text(CLUSTER_AGENT_README_MD, encoding='utf-8', newline='\n')
    (stage / 'requirements-linux.txt').write_text(
        'numpy>=1.26,<3\nscipy>=1.13\npsutil>=5.9\ntorch>=2.4\nmaturin>=1.9.4,<2\ncertifi>=2024.2\npytest>=8\n',
        encoding='utf-8',
        newline='\n',
    )

    # 6. CHECKSUMS.json
    checksums = {}
    for f in sorted(stage.rglob('*')):
        if f.is_file():
            checksums[f.relative_to(stage).as_posix()] = file_hash(f)
    write_json(stage / 'CHECKSUMS.json', checksums)

    # 7. Build tarball with clean executable modes on .sh and .sbatch files
    archive_name = 'slot_v2_md_engaging_v1'
    archive_path = out / f'{archive_name}.tar.gz'

    def _tar_filter(info: tarfile.TarInfo) -> tarfile.TarInfo:
        if info.name.endswith(('.sh', '.sbatch')):
            info.mode = 0o755
        return info

    with tarfile.open(archive_path, 'w:gz') as tar:
        tar.add(stage, arcname=archive_name, filter=_tar_filter)

    # 8. Clean-extraction verification outside the repository!
    with tempfile.TemporaryDirectory(prefix='md-engaging-verify-') as tmpd:
        with tarfile.open(archive_path, 'r:gz') as tar:
            tar.extractall(tmpd, filter='data')
        ext = Path(tmpd) / archive_name
        loaded_cs = json.loads((ext / 'CHECKSUMS.json').read_text(encoding='utf-8'))
        for rel, exp in loaded_cs.items():
            ep = ext / rel
            require(ep.is_file() and file_hash(ep) == exp, f'Extracted checksum failure: {rel}')
        # Verify LF endings on all shell/sbatch scripts
        for rel in (
            'scripts/setup_engaging_env.sh',
            'scripts/build_pikapro_md_linux.sh',
            'slurm/engaging_md_train.sbatch',
        ):
            raw_bytes = (ext / rel).read_bytes()
            require(b'\r\n' not in raw_bytes, f'CRLF found in Linux script: {rel}')
        # Verify every packaged .py file compiles cleanly
        py_checked = 0
        for pyf in sorted(ext.rglob('*.py')):
            if 'pikapro-md-source' in pyf.parts:
                continue
            py_compile.compile(str(pyf), doraise=True)
            py_checked += 1
        # Verify parent checkpoint & roster contents
        import torch
        parent_obj = torch.load(ext / 'data/parent_w256_10m_seed0.pt', weights_only=True, map_location='cpu')
        require(parent_obj['cursor']['games'] == 10485760, 'Parent games mismatch')
        require(parent_obj['config']['width'] == 256 and parent_obj['config']['cond_dim'] == 64, 'Parent dims mismatch')
        roster_obj = json.loads((ext / 'data/roster_md_v1.json').read_text(encoding='utf-8'))
        require(roster_obj['teams'] == 985 and roster_obj['carryover_count'] == 921 and roster_obj['md_competitive_count'] == 64,
                f'Unexpected roster counts: {roster_obj["teams"]}')

    report = {
        'schema': 'slot-v2-md-engaging-handoff-v1',
        'archive': binding(archive_path),
        'archive_mb': round(archive_path.stat().st_size / (1024 ** 2), 2),
        'packaged_files': len(checksums),
        'pikapro_md_source_files': n_rust,
        'python_files_compiled': py_checked,
        'parent_checkpoint': {
            'file': 'data/parent_w256_10m_seed0.pt',
            'sha256': file_hash(stage / 'data/parent_w256_10m_seed0.pt'),
            'inherited_games': 10485760,
            'width': 256,
            'cond_dim': 64,
        },
        'roster': {
            'file': 'data/roster_md_v1.json',
            'teams': roster_obj['teams'],
            'families': roster_obj['families'],
            'carryover_count': roster_obj['carryover_count'],
            'md_competitive_count': roster_obj['md_competitive_count'],
            'md_team_sample_prob': 0.5,
        },
        'showdown_datagen_commit': 'fa76963dc18f29769c412915476caec2864aff5a',
        'clean_extraction_verified': True,
    }
    write_json(out / 'report.json', report)
    print(json.dumps(report, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
