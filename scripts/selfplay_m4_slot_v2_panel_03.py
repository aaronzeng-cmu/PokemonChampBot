"""Prospective Milestone 4 qualification of NativeSlotPolicyV2 vs P3BS on development panel 03.

Verifies zero exposure of panel 03 across training, imitation, and P3BS pools, freezes the
side-swapped schedule across 64 fresh unexposed families and 3 P3BS ancestries (1,536 pairs
per opponent = 9,216 games across heuristic, variant, and visible-gender helper), and
evaluates the exact Milestone 4 qualification gates. All 55 final families remain sealed.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import selfplay_m3_pools as pools  # noqa: E402
from scripts import selfplay_native_evaluate as evaluate, selfplay_native_profile as native  # noqa: E402
from scripts.selfplay_m4_capacity_battles import _play as play_model  # noqa: E402
from scripts.selfplay_m4_occupied_helper import play as play_helper  # noqa: E402
from scripts.selfplay_m4_panel_preflight import scan  # noqa: E402
from scripts.selfplay_native_teacher import settings  # noqa: E402
from scripts.selfplay_occupied_targets import _analysis  # noqa: E402
from src.doubles.selfplay import archival_contract as archive, fast_path  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output  # noqa: E402
from src.doubles.selfplay.competence_assets import checkpoint_path, stage_models  # noqa: E402
from src.doubles.selfplay.evaluation_schedule import mirrored_contexts  # noqa: E402
from src.doubles.selfplay.helper_opponent import VISIBLE_GENDER_VERSION  # noqa: E402
from src.doubles.selfplay.native_slot_policy import SlotObservation  # noqa: E402
from src.doubles.selfplay.native_slot_policy_v2 import NativeSlotPolicyV2  # noqa: E402
from src.doubles.selfplay.pikapro_env import FORMAT, load_pikapro  # noqa: E402
from src.doubles.selfplay.preview_study import assets  # noqa: E402
from src.doubles.selfplay.provenance import canonical_bytes, file_hash, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402
from src.doubles.selfplay.smoke_model import parameter_hash  # noqa: E402


RESERVED = ROOT / 'config/selfplay/m4_development_panel_03.json'
PANEL_01 = ROOT / 'config/selfplay/m4_development_panel_01.json'
PANEL_02 = ROOT / 'config/selfplay/m4_development_panel_02.json'
PANEL_OPENING = ROOT / 'tmp/selfplay-m4-development-supplement-03-opening.json'
SCHEMA = 'm4-slot-v2-panel03-v1'
PHASE = 'm4-slot-v2-panel03'
OPPONENTS = ('heuristic', 'variant', 'helper')
ANCESTRIES = (2026103001, 2026103002, 2026103003)
ROTATIONS = 4
BOOTSTRAP_SEED = 2026112904
WALL_SECONDS = 7200

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001


def _set_power_hold(active: bool) -> bool:
    if os.name != 'nt':
        return False
    flags = (ES_CONTINUOUS | ES_SYSTEM_REQUIRED) if active else ES_CONTINUOUS
    try:
        return bool(ctypes.windll.kernel32.SetThreadExecutionState(flags))
    except Exception:
        return False


def _panel() -> tuple[dict, set[str]]:
    d = archive.strict_json(RESERVED)
    panel = d['panel']
    ids = [r['team_id'] for r in panel]
    families = {r['team_id']: r['family_id'] for r in panel}
    banned = {t for r in panel for t in r['all_team_ids']} | {a for r in panel for a in r['family_aliases']}
    require(d['counts']['panel_games_played'] == 0 and len(panel) == 64 and len(set(families.values())) == 64,
            'Expected unopened 64-family development panel 03')
    for other in (PANEL_01, PANEL_02):
        od = archive.strict_json(other)
        otokens = {t for r in od['panel'] for t in r['all_team_ids']} | {a for r in od['panel'] for a in r['family_aliases']}
        require(banned.isdisjoint(otokens), f'Panel 03 overlaps {other.name}')
    return {'ids': ids, 'families': families}, banned


def _record_opening(plan_path: Path, output: Path):
    record = {
        'reservation': binding(RESERVED),
        'plan': binding(plan_path),
        'output': str(output),
        'opened_at_unix': time.time(),
        'final_family_games': 0,
    }
    with PANEL_OPENING.open('xb') as stream:
        stream.write(canonical_bytes(record) + b'\n')
        stream.flush()
        os.fsync(stream.fileno())
    return binding(PANEL_OPENING)


def run(out: Path, candidate_report_path: Path) -> Path:
    started = time.perf_counter()
    require(not PANEL_OPENING.exists(), 'Supplemental development panel 03 has already been opened')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

    teams, banned = _panel()
    cand_report = archive.strict_json(candidate_report_path)
    require(cand_report['final_family_games'] == 0 and cand_report['reserved_panel_games'] == 0
            and cand_report['screens']['lower95_above_50'],
            'Candidate must pass spent-family qualification with zero reserved/final exposure')
    ckpt_path = archive.checked(cand_report['ppo']['checkpoint'])

    # Exposure check: verify zero panel-03 tokens appear in candidate report or imitation report.
    hits, scanned = scan([candidate_report_path, ROOT / 'tmp/m4-goal-slot-aware-imitation-01/plan.json'], banned)
    require(not hits, f'Panel 03 exposure detected in candidate receipts: {hits}')

    pk = load_pikapro()
    from pikapro.rl import VecEnv, action_table

    fast_path.enable()
    parent, dex, corpora, work, pin = settings()
    _, accepted, _, _ = assets()
    corpus = corpora['train']
    require(set(teams['ids']) <= set(corpus.team_ids), 'Panel 03 team IDs missing from corpus')

    # Build NativeSlotPolicyV2 and load frozen candidate weights.
    probe_env = VecEnv(FORMAT, n=1, teams=((corpus.team(teams['ids'][0])['packed_team'],
                                            corpus.team(teams['ids'][1])['packed_team']),),
                       threads=1, masks='joint', opponent='external')
    layout = SlotObservation.from_columns(probe_env.observation['columns'])
    slot_size = pk.ActionSpace(FORMAT).slot_size
    del probe_env

    device = parent['design']['device']
    design_cfg = cand_report['design']
    model = NativeSlotPolicyV2(layout, action_table(FORMAT), slot_size,
                               width=design_cfg['width'], cond_dim=design_cfg['cond_dim']).to(device).eval()
    loaded = torch.load(ckpt_path, weights_only=True, map_location='cpu')
    model.load_state_dict(loaded['model'], strict=True)
    model_hash = parameter_hash(model)

    incumbent = {str(s): binding(checkpoint_path(s, 'final')) for s in ANCESTRIES}
    rows = {str(s): mirrored_contexts(s, PHASE, teams['ids'], ROTATIONS) for s in ANCESTRIES}
    design = {
        'ancestries': list(ANCESTRIES),
        'rotations': ROTATIONS,
        'bootstrap_seed': BOOTSTRAP_SEED,
        'opponents': list(OPPONENTS),
        'wall_seconds': WALL_SECONDS,
        'minimum_primary_lower': 0.50,
        'minimum_paired_lower': 0.0,
        'secondary_lower': -0.05,
        'schedule': 'side-swapped',
    }

    out = fresh_output(out)
    out.mkdir(parents=True)
    plan_path = out / 'plan.json'
    plan = {
        'schema': SCHEMA,
        'reservation': binding(RESERVED),
        'teams': teams,
        'design': design,
        'engine': f'pikapro-{pk.__version__}',
        'rows': rows,
        'incumbent': incumbent,
        'candidate_report': binding(candidate_report_path),
        'candidate_checkpoint': binding(ckpt_path),
        'candidate_model_sha256': model_hash,
        'helper_version': VISIBLE_GENDER_VERSION,
        'exposure_scan': {'files': scanned, 'hits': hits, 'clean': True},
        'sources': {
            'src/doubles/selfplay/native_slot_policy_v2.py': file_hash(ROOT / 'src/doubles/selfplay/native_slot_policy_v2.py'),
            'scripts/selfplay_m4_slot_v2_panel_03.py': file_hash(Path(__file__)),
        },
        'final_family_games': 0,
        'panel_games_played': 0,
    }
    write_json(plan_path, plan)

    opening = _record_opening(plan_path, out)
    write_json(out / 'execution.json', {'plan': binding(plan_path), 'opening': opening})
    work_eval = pools.pool_with(work, 'train', teams['ids'], teams['families'])
    deadline = started + WALL_SECONDS - 120

    receipts, eval_stats, screens = {}, {}, {}
    total_games = 0
    power_hold = _set_power_hold(True)
    try:
        for opponent in OPPONENTS:
            if opponent != 'heuristic' and not screens['primary']:
                break
            folder = out / opponent
            folder.mkdir()
            values = {}
            for seed in ANCESTRIES:
                key = str(seed)
                arm = folder / key
                arm.mkdir()
                scheduled = [dict(row, opponent='heuristic' if opponent == 'helper' else opponent) for row in rows[key]]
                cand = evaluate.play(arm / 'slot_v2', model, scheduled, work_eval, pin, corpora, dex, opponent,
                                     deadline=deadline, encode=layout.encode, visible_gender_helper=True)
                cand_scores = [(x + 1) / 2 for x in cand['outcomes']]
                models, _, _ = stage_models(parent, accepted, seed, 'final')
                pools.typeless(models)
                if opponent == 'helper':
                    inc = play_helper(arm / 'p3bs', scheduled, work_eval, pin, corpora, dex, deadline,
                                      model=models['learner'])
                else:
                    inc = play_model(arm / 'p3bs', {'learner': models['learner']}, work_eval, pin, corpora, dex,
                                     scheduled, opponent, deadline)
                values[key] = {'filtered': cand | {'scores': cand_scores}, 'p3bs': inc}
                total_games += 2 * len(scheduled)
                print(f'{seed} vs {opponent}: slot_v2 {np.mean(cand_scores):.3f}, '
                      f'P3BS {np.mean(inc["scores"]):.3f} (elapsed {time.perf_counter()-started:.0f}s)', flush=True)
            write_json(folder / 'scores.json', values)
            receipts[opponent] = binding(folder / 'scores.json')
            eval_stats[opponent] = _analysis(values, plan)
            if opponent == 'heuristic':
                screens['primary'] = (eval_stats[opponent]['candidate']['lower95'] > design['minimum_primary_lower']
                                      and eval_stats[opponent]['paired']['lower95'] > design['minimum_paired_lower'])
            else:
                screens[opponent] = eval_stats[opponent]['paired']['lower95'] >= design['secondary_lower']

        report_path = out / 'report.json'
        write_json(report_path, {
            'plan': binding(plan_path),
            'opening': opening,
            'scores': receipts,
            'stats': eval_stats,
            'screens': screens,
            'qualifies_for_final_confirmation': len(screens) == 3 and all(screens.values()),
            'panel_games_played': total_games,
            'final_family_games': 0,
            'power_hold': power_hold,
            'wall_seconds': time.perf_counter() - started,
        })
        return report_path
    finally:
        _set_power_hold(False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--candidate-report', type=Path,
                        default=ROOT / 'tmp/m4-goal-slot-v2-broad-01/report.json')
    args = parser.parse_args()
    print(run(args.out, args.candidate_report), flush=True)
