"""Preflight, freeze, and execute the occupied-target prospective comparison on development panel 02.

Keeps config/selfplay/m4_development_panel_01.json, scripts/selfplay_m4_panel_preflight.py,
and scripts/selfplay_m4_occupied_panel.py untouched so all prior receipts remain valid.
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import selfplay_lineage as L  # noqa: E402
from scripts import selfplay_m3_pools as pools  # noqa: E402
from scripts import selfplay_m4_occupied_panel as panel01_runner  # noqa: E402
from scripts import selfplay_m4_panel_preflight as pf  # noqa: E402
from scripts.selfplay_m4_capacity_battles import _play as play_model  # noqa: E402
from scripts.selfplay_m4_occupied_helper import play as play_helper  # noqa: E402
from scripts.selfplay_native_teacher import settings  # noqa: E402
from scripts.selfplay_occupied_targets import _analysis, play_rule  # noqa: E402
from src.doubles.selfplay import archival_contract as archive, fast_path  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output, seal  # noqa: E402
from src.doubles.selfplay.competence_assets import PROPOSAL, checkpoint_path, stage_models  # noqa: E402
from src.doubles.selfplay.evaluation_schedule import mirrored_contexts  # noqa: E402
from src.doubles.selfplay.helper_opponent import VISIBLE_GENDER_VERSION  # noqa: E402
from src.doubles.selfplay.occupied_target_policy import OccupiedTargetHeuristic  # noqa: E402
from src.doubles.selfplay.pikapro_env import load_pikapro  # noqa: E402
from src.doubles.selfplay.preview_study import assets  # noqa: E402
from src.doubles.selfplay.provenance import canonical_bytes, file_hash, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402


RESERVED = ROOT / 'config/selfplay/m4_development_panel_02.json'
PANEL_OPENING = ROOT / 'tmp/selfplay-m4-development-supplement-02-opening.json'
SCHEMA = 'm4-occupied-supplement-02-v1'
PHASE = 'm4-occupied-supplement-02'
OPPONENTS = ('heuristic', 'variant', 'helper')
ROTATIONS = (8, 6, 4)
PREPARATION_AND_AUDIT_SECONDS = 600
FORECAST_MARGIN = 1.10
BOOTSTRAP_SEED = 2026112901

# Prevent Windows sleep during unattended evaluation runs.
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


def _panel() -> dict:
    reservation = archive.strict_json(RESERVED)
    panel = reservation['panel']
    ids = [row['team_id'] for row in panel]
    families = {row['team_id']: row['family_id'] for row in panel}
    require(reservation['counts']['panel_games_played'] == 0
            and len(panel) == len(set(families.values())) == len(families) == reservation['counts']['reserved'],
            'Expected the unopened 64-family supplemental panel 02')
    return {'ids': ids, 'families': families}


def preflight(out: Path, target_rule_plan: Path, helper_plan: Path) -> Path:
    require(not PANEL_OPENING.exists(), 'Supplemental development panel 02 has already been opened')
    out = fresh_output(out)
    out.mkdir(parents=True)
    d = json.loads(RESERVED.read_text(encoding='utf-8'))
    require(d['counts']['panel_games_played'] == 0, 'Panel 02 already opened')
    teams = {t for r in d['panel'] for t in r['all_team_ids']}
    fams = {a for r in d['panel'] for a in r['family_aliases']}
    require(len(teams) == d['counts']['reserved_teams'] and len(d['panel']) == d['counts']['reserved'],
            'Reservation counts changed')
    banned = teams | fams

    # Also verify strict disjointness from panel 01.
    p1 = json.loads(pf.RESERVED.read_text(encoding='utf-8'))
    p1_tokens = {t for r in p1['panel'] for t in r['all_team_ids']} | {a for r in p1['panel'] for a in r['family_aliases']}
    require(banned.isdisjoint(p1_tokens), 'Panel 02 overlaps Panel 01')

    p3bo_proposal = Path(archive.manifest(L.P3BO_RUN)['proposal']['path'])
    proposals = [L.P3BM_PROPOSAL, p3bo_proposal, Path(PROPOSAL), L.P3BO_RUN, ROOT / 'tmp/selfplay-m3-pools-01/basis/teams.json']
    receipts = sorted(set(pf.walk(pf.REP / 'lineages')) | set(pf.walk(pf.REP / 'arms')))
    h1, n1 = pf.scan(proposals, banned)
    h2, n2 = pf.scan(receipts, banned)
    t3 = json.loads(archive.checked(archive.manifest(ROOT / 'tmp/selfplay-m3-pools-01/basis/run-manifest.json')['artifacts']['teams.json']).read_text(encoding='utf-8'))
    pool_lists = {
        'p3bm_teams': archive.manifest(L.P3BM_PROPOSAL)['team_ids'],
        'p3bo_train': archive.manifest(p3bo_proposal)['pool']['selected']['train'],
        'p3bs_train': archive.manifest(Path(PROPOSAL))['pool']['selected']['train'],
        'historical_ppo': t3['historical'],
    }
    pools_check = {k: {'teams': len(v), 'reserved_hits': sorted(set(v) & banned)} for k, v in pool_lists.items()}
    require(all(v['teams'] > 0 for v in pools_check.values()), 'Empty stage pool')
    control, _ = pf.scan([ROOT / 'tmp/selfplay-m3-pools-01/basis/teams.json'], set(t3['historical'][:4]))
    require(control and len(next(iter(control.values()))) == 4, 'Scanner positive control failed')

    exact = pf.target_rule_inputs(target_rule_plan, banned, helper_plan)
    clean = not (h1 or h2 or any(v['reserved_hits'] for v in pools_check.values())) and exact['clean']
    report = {
        'reservation': binding(RESERVED),
        'reserved_teams': len(teams),
        'reserved_aliases': len(fams),
        'disjoint_from_panel_01': True,
        'proposals': {'files': n1, 'hits': h1},
        'receipts': {'files': n2, 'hits': h2},
        'pools': pools_check,
        'positive_control': '4 of 4 known historical IDs found',
        'target_rule': exact,
        'clean': clean,
    }
    write_json(out / 'report.json', report)
    require(clean, 'Exposure preflight failed on panel 02')
    return seal(out, {'schema': 'm4-panel-02-preflight-v1', 'clean': clean, 'panel_games_played': 0, 'final_family_games': 0})


def _evidence(screen_path: Path, helper_path: Path, preflight_path: Path):
    screen = archive.strict_json(screen_path)
    screen_pointer = binding(screen_path)
    helper = archive.strict_json(helper_path)
    pf_report = archive.strict_json(preflight_path)
    require(screen['final_family_games'] == helper['final_family_games'] == 0, 'Confirmation families were accessed')
    exact = pf_report['target_rule']
    require(pf_report['clean'] and exact['clean'] and pf_report['reservation'] == binding(RESERVED)
            and exact['plan'] == screen_pointer and exact['independent_recheck']['plan'] == helper['plan']
            and exact['independent_recheck']['opponent'] == VISIBLE_GENDER_VERSION,
            'Exact prospective exposure preflight for panel 02 is required')
    helper_plan = archive.strict_json(archive.checked(helper['plan']))
    require(exact['checkpoints'] == screen['incumbent'] == helper_plan['incumbent']
            and helper_plan['primary_plan'] == screen_pointer and screen['rows'] == helper_plan['rows'],
            'The artifact or evaluation assignment changed')
    for path in exact['paths']:
        archive.checked(path)
    for path in exact['sources'].values():
        archive.checked(path)
    sources = screen['sources'] | helper_plan['sources']
    require(all(file_hash(ROOT / name) == expected for name, expected in sources.items()), 'Qualified source changed')

    heuristic_path = archive.checked(helper_plan['primary_score_receipt'])
    variant_path = screen_path.resolve().parent / 'variant/scores.json'
    analyses = {
        'heuristic': _analysis(archive.strict_json(heuristic_path), screen),
        'variant': _analysis(archive.strict_json(variant_path), screen),
        'helper': _analysis(archive.strict_json(archive.checked(helper['scores'])), helper_plan),
    }
    require(analyses['helper'] == helper['stats'] and helper['secondary_pass'], 'Independent score or gate changed')
    design = screen['design']
    require(analyses['heuristic']['candidate']['lower95'] > design['minimum_primary_lower']
            and analyses['heuristic']['paired']['lower95'] > design['minimum_paired_lower']
            and all(analyses[k]['paired']['lower95'] >= design['secondary_lower'] for k in ('variant', 'helper')),
            'Spent-family evidence misses a qualification gate')
    seconds = {
        'heuristic': heuristic_path.stat().st_mtime - screen_path.stat().st_mtime,
        'variant': variant_path.stat().st_mtime - heuristic_path.stat().st_mtime,
        'helper': helper['wall_seconds'],
    }
    require(all(v > 0 for v in seconds.values()), 'Spent-family timing is unavailable')
    return screen, analyses, sources, seconds, binding(variant_path)


def _design(prior: dict, seconds: dict, families: int, spent_cases: int):
    design = prior['design']
    forecast = {
        r: FORECAST_MARGIN * sum(seconds.values()) * (2 * families * len(design['ancestries']) * r) / spent_cases
        + PREPARATION_AND_AUDIT_SECONDS
        for r in ROTATIONS
    }
    rotations = next((r for r in ROTATIONS if forecast[r] < design['wall_seconds']), None)
    require(rotations is not None, f'Smallest full supplemental comparison forecasts {forecast[min(ROTATIONS)]:.0f}s')
    return design | {'rotations': rotations, 'bootstrap_seed': BOOTSTRAP_SEED, 'opponents': list(OPPONENTS)}, forecast


def prepare(out: Path, screen: Path, helper: Path, preflight_report: Path) -> Path:
    started = time.perf_counter()
    require(not PANEL_OPENING.exists(), 'Supplemental development panel 02 has been opened')
    out = fresh_output(out)
    prior, stats, sources, seconds, variant = _evidence(screen, helper, preflight_report)
    teams = _panel()
    seeds = prior['design']['ancestries']
    count = len(teams['ids'])
    spent_cases = stats['heuristic']['paired_games']
    design, forecast = _design(prior, seconds, count, spent_cases)
    rows = {str(seed): mirrored_contexts(seed, PHASE, teams['ids'], design['rotations']) for seed in seeds}
    cases = sum(map(len, rows.values()))
    observed = stats['heuristic']['candidate']
    spent_margin = max(observed['mean'] - observed['lower95'], observed['upper95'] - observed['mean'])
    variance_multiplier = max(len(prior['teams']['ids']) / count, spent_cases / cases)
    out.mkdir(parents=True)
    plan = out / 'plan.json'
    write_json(plan, {
        'schema': SCHEMA,
        'reservation': binding(RESERVED),
        'teams': teams,
        'design': design,
        'engine': prior['engine'],
        'rows': rows,
        'incumbent': prior['incumbent'],
        'learner_version': prior['learner_version'],
        'helper_version': VISIBLE_GENDER_VERSION,
        'evidence': {
            'screen': binding(screen),
            'helper': binding(helper),
            'preflight': binding(preflight_report),
            'variant_scores': variant,
        },
        'forecast': {
            'spent_cases': spent_cases,
            'spent_seconds': seconds,
            'paired_cases_per_opponent': cases,
            'limit_seconds': design['wall_seconds'],
            'seconds_by_rotation': forecast,
            'observed_absolute_margin': spent_margin,
            'projected_absolute_margin': spent_margin * variance_multiplier ** 0.5,
            'preparation_and_audit_allowance_seconds': PREPARATION_AND_AUDIT_SECONDS,
        },
        'sources': sources | {'scripts/selfplay_m4_occupied_panel_02.py': file_hash(Path(__file__))},
        'final_family_games': 0,
        'panel_games_played': 0,
        'preparation_seconds': time.perf_counter() - started,
    })
    return plan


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


def execute(out: Path, plan_path: Path) -> Path:
    started = time.perf_counter()
    require(not PANEL_OPENING.exists(), 'Supplemental development panel 02 has already been opened')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    out = fresh_output(out)
    plan = archive.strict_json(plan_path)
    require(plan['schema'] == SCHEMA and plan['reservation'] == binding(RESERVED)
            and plan['teams'] == _panel() and plan['helper_version'] == VISIBLE_GENDER_VERSION
            and plan['panel_games_played'] == plan['final_family_games'] == 0,
            'Expected the unopened frozen panel 02 plan')
    design = plan['design']
    expected = {str(seed): mirrored_contexts(seed, PHASE, plan['teams']['ids'], design['rotations'])
                for seed in design['ancestries']}
    require(plan['rows'] == expected, 'Frozen side-swapped schedule changed')
    prior, stats, sources, seconds, variant = _evidence(
        *(archive.checked(plan['evidence'][name]) for name in ('screen', 'helper', 'preflight')))
    frozen_design, _ = _design(prior, seconds, len(plan['teams']['ids']), stats['heuristic']['paired_games'])
    require(variant == plan['evidence']['variant_scores'] and plan['incumbent'] == prior['incumbent']
            and plan['engine'] == prior['engine'] and design == frozen_design
            and plan['sources'] == sources | {'scripts/selfplay_m4_occupied_panel_02.py': file_hash(Path(__file__))},
            'Frozen policies, engines or thresholds changed')
    load_pikapro()
    fast_path.enable()
    parent, dex, corpora, work, pin = settings()
    _, accepted, _, _ = assets()
    rule = OccupiedTargetHeuristic(dex)
    teams = plan['teams']
    require(rule.version == plan['learner_version'] == prior['learner_version']
            and set(teams['ids']) <= set(corpora['train'].team_ids),
            'Frozen policy or supplemental membership changed')
    for seed in design['ancestries']:
        require(archive.checked(plan['incumbent'][str(seed)]) == checkpoint_path(seed, 'final'),
                'P3BS endpoint changed')
    work = pools.pool_with(work, 'train', teams['ids'], teams['families'])
    deadline = started + design['wall_seconds'] - plan['preparation_seconds'] - 120
    out.mkdir(parents=True)
    opening = _record_opening(plan_path, out)
    write_json(out / 'execution.json', {'plan': binding(plan_path), 'opening': opening})
    receipts, eval_stats, screens = {}, {}, {}
    games = 0
    power_hold = _set_power_hold(True)
    try:
        for opponent in OPPONENTS:
            if opponent != 'heuristic' and not screens['primary']:
                break
            folder = out / opponent
            folder.mkdir()
            values = {}
            for seed in design['ancestries']:
                key = str(seed)
                arm = folder / key
                arm.mkdir()
                rows = [dict(row, opponent='heuristic' if opponent == 'helper' else opponent) for row in plan['rows'][key]]
                models, _, _ = stage_models(parent, accepted, seed, 'final')
                pools.typeless(models)
                if opponent == 'helper':
                    candidate = play_helper(arm / 'filtered', rows, work, pin, corpora, dex, deadline, rule=rule)
                    incumbent = play_helper(arm / 'p3bs', rows, work, pin, corpora, dex, deadline, model=models['learner'])
                else:
                    candidate = play_rule(arm / 'filtered', rows, work, pin, corpora, dex, rule, opponent, deadline)
                    incumbent = play_model(arm / 'p3bs', {'learner': models['learner']}, work, pin, corpora, dex,
                                           rows, opponent, deadline)
                require(candidate['opponent_version'] == incumbent['opponent_version'], 'Opponent changed between arms')
                values[key] = {'filtered': candidate, 'p3bs': incumbent}
                games += 2 * len(rows)
                print(f'{seed} vs {opponent}: filtered {np.mean(candidate["scores"]):.3f}, '
                      f'P3BS {np.mean(incumbent["scores"]):.3f} (elapsed {time.perf_counter()-started:.0f}s)', flush=True)
            write_json(folder / 'scores.json', values)
            receipts[opponent] = binding(folder / 'scores.json')
            eval_stats[opponent] = _analysis(values, plan)
            if opponent == 'heuristic':
                screens['primary'] = (eval_stats[opponent]['candidate']['lower95'] > design['minimum_primary_lower']
                                      and eval_stats[opponent]['paired']['lower95'] > design['minimum_paired_lower'])
            else:
                screens[opponent] = eval_stats[opponent]['paired']['lower95'] >= design['secondary_lower']
        report = out / 'report.json'
        write_json(report, {
            'plan': binding(plan_path),
            'opening': opening,
            'scores': receipts,
            'stats': eval_stats,
            'screens': screens,
            'qualifies_for_final_confirmation': len(screens) == 3 and all(screens.values()),
            'panel_games_played': games,
            'final_family_games': 0,
            'power_hold': power_hold,
            'wall_seconds': plan['preparation_seconds'] + time.perf_counter() - started,
        })
        return report
    finally:
        _set_power_hold(False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_subparsers(dest='action', required=True)
    pf_cmd = action.add_parser('preflight')
    pf_cmd.add_argument('--out', type=Path, required=True)
    pf_cmd.add_argument('--target-rule-plan', type=Path, required=True)
    pf_cmd.add_argument('--helper-plan', type=Path, required=True)
    prep_cmd = action.add_parser('prepare')
    prep_cmd.add_argument('--out', type=Path, required=True)
    prep_cmd.add_argument('--screen', type=Path, required=True)
    prep_cmd.add_argument('--helper', type=Path, required=True)
    prep_cmd.add_argument('--preflight', type=Path, required=True)
    run_cmd = action.add_parser('run')
    run_cmd.add_argument('--out', type=Path, required=True)
    run_cmd.add_argument('--plan', type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'preflight':
        print(preflight(args.out, args.target_rule_plan, args.helper_plan), flush=True)
    elif args.action == 'prepare':
        print(prepare(args.out, args.screen, args.helper, args.preflight), flush=True)
    else:
        print(execute(args.out, args.plan), flush=True)
