"""Freeze, execute (only with approved exact plan SHA-256), and audit Milestone 6 confirmation of NativeSlotPolicyV2.

Keeps all 55 final families strictly sealed during `prepare` (`final_family_games: 0`).
Opening the 55-family panel in `execute` requires `--approved-plan-sha256` matching the
frozen plan's exact SHA-256 and writes the one-shot opening ledger `tmp/selfplay-m6-final-opening.json`.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import ctypes
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION  # noqa: E402
from scripts import selfplay_m3_pools as pools  # noqa: E402
from scripts.selfplay_native_teacher import settings  # noqa: E402
from scripts.selfplay_occupied_confirmation import (  # noqa: E402
    AUDIT_ALLOWANCE,
    EXPOSURE,
    FAMILIES,
    OPENING,
    PRIMARY_ROTATIONS,
    SECONDARY_ROTATIONS,
    TIMING_MULTIPLIER,
    WALL_SECONDS,
    add_final_scope,
    grouped_scores,
    helper_runtime,
)
from scripts.selfplay_occupied_reference_audit import audit_arm  # noqa: E402
from scripts.selfplay_occupied_reference_bench import OPPONENTS, play as play_p3bs  # noqa: E402
from scripts.selfplay_occupied_targets import _analysis  # noqa: E402
from scripts.selfplay_slot_v2_reference_bench import (  # noqa: E402
    _reserved_all,
    behavior_version,
    load_frozen_slot_v2,
    play_slot_v2,
)
from src.doubles.selfplay import archival_contract as archive, fast_path  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output  # noqa: E402
from src.doubles.selfplay.competence_assets import checkpoint_path, stage_models  # noqa: E402
from src.doubles.selfplay.diverse_design import runtime_fingerprint  # noqa: E402
from src.doubles.selfplay.diverse_scope import SplitCorpus, eligible  # noqa: E402
from src.doubles.selfplay.evaluation_schedule import mirrored_contexts  # noqa: E402
from src.doubles.selfplay.preview_study import assets  # noqa: E402
from src.doubles.selfplay.provenance import canonical_bytes, file_hash, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402
from src.doubles.selfplay.validation_sources import import_closure  # noqa: E402


SCHEMA = 'm6-slot-v2-reference-confirmation-v1'
ARMS = ('slot_v2', 'p3bs')
STATISTICS = {
    'minimum_primary_lower': 0.50,
    'minimum_paired_lower': 0.0,
    'secondary_lower': -0.05,
    'bootstrap_seed': 2026112906,
    'bootstrap_draws': 10000,
    # 55-family asymptotic floor for NativeSlotPolicyV2 is 3.46 pp (two-way) / 6.82 pp (conservative family-scale).
    'target_primary_half_width': 0.07,
}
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


def closed_evidence(prospective_path: Path, audit_path: Path, pilot_audit_path: Path):
    result = archive.strict_json(prospective_path)
    verified = archive.strict_json(audit_path)
    plan = archive.strict_json(archive.checked(result['plan']))
    require(result['qualifies_for_final_confirmation'] is True and all(result['screens'].values())
            and verified['games'] == result['panel_games_played']
            and verified['screens'] == result['screens']
            and verified['stats'] == result['stats']
            and verified['final_family_games'] == result['final_family_games'] == 0,
            'Independently audited prospective qualification is required')
    cold = archive.strict_json(pilot_audit_path)
    pilot = archive.strict_json(archive.checked(cold['pilot']))
    timing_plan = archive.strict_json(archive.checked(pilot['plan']))
    require(cold['replayed_games'] == 18 and cold['final_family_games'] == pilot['final_family_games'] == 0
            and cold['max_log_prob_diff'] < 1e-4 and cold['max_value_diff'] < 1e-4
            and all(item['queries'] == 0 for item in cold['damage_fallbacks'])
            and timing_plan['candidate_checkpoint'] == plan['candidate_checkpoint']
            and timing_plan['incumbent'] == plan['incumbent']
            and all(file_hash(ROOT / p) == sha for p, sha in (timing_plan['sources'] | plan['sources']).items()),
            'The exact NativeSlotPolicyV2 artifact, comparators, and pinned reference cold replay must qualify')
    return result, plan, cold, pilot, timing_plan


def final_panel(exposure_path: Path, work: dict, prospective_plan: dict):
    """Select one eligible representative per unseen final family (strictly 55 sealed families)."""
    historical = archive.manifest(exposure_path)
    require(historical['build'] == work['build'], 'Reference build differs from the exposure ledger')
    old_pool = historical['pool']
    corpora_pin = old_pool['corpora']['final']
    build = archive.manifest(archive.checked(work['build']))
    final = SplitCorpus(archive.checked(corpora_pin), corpora_pin['sha256'], build['engine']['tree_sha256'], 'final')
    aliases, excluded_teams = _reserved_all()
    excluded = (set(old_pool['previously_exposed_family_ids']) | set(aliases)
                | {row['family_id'] for row in old_pool['teams'].values()}
                | set(prospective_plan['teams']['families'].values()))
    allowed, skipped = eligible(final)
    keys = sorted((final.team(team)['family_id'], team) for team in allowed if team not in excluded_teams)
    representatives = {}
    for family, team in keys:
        if family not in excluded:
            representatives.setdefault(family, team)
    require(len(representatives) == FAMILIES,
            f'Expected exactly {FAMILIES} eligible sealed final families, got {len(representatives)}')
    team_ids = list(representatives.values())
    return final, {
        'ids': team_ids,
        'families': {team: family for family, team in representatives.items()},
        'metadata_ineligible_teams': len(skipped),
        'exposure_ledger_families': len(excluded),
        'representative_rule': 'Lowest team ID with six unique species and a valid pinned runtime team',
    }


def _two_way_variance(prospective_plan: dict, prospective_report: dict):
    """Decompose Panel 03 primary scores into own-family, opp-family, and residual variance."""
    sc = archive.strict_json(archive.checked(prospective_report['scores']['heuristic']))
    teams = prospective_plan['teams']
    lf_map, of_map, all_y = defaultdict(list), defaultdict(list), []
    for seed, rows in prospective_plan['rows'].items():
        for r, y in zip(rows, sc[seed]['filtered']['scores'], strict=True):
            ls = r['learner_side']
            lf = teams['families'][teams['ids'][r['teams'][ls]]]
            of = teams['families'][teams['ids'][r['teams'][1 - ls]]]
            lf_map[lf].append(y)
            of_map[of].append(y)
            all_y.append(y)
    y_var = float(np.var(all_y, ddof=1))
    n_g = len(next(iter(lf_map.values())))
    var_lf = max(0.0, float(np.var([np.mean(v) for v in lf_map.values()], ddof=1)) - y_var / n_g)
    var_of = max(0.0, float(np.var([np.mean(v) for v in of_map.values()], ddof=1)) - y_var / n_g)
    var_e = max(0.0, y_var - var_lf - var_of)
    return {'total_var': y_var, 'var_own_family': var_lf, 'var_opp_family': var_of, 'var_residual': var_e}


def design(report: dict, plan: dict, cold: dict, pilot: dict):
    ancestries = plan['design']['ancestries']
    cost = {}
    for name in OPPONENTS:
        arms = [arm for pair in pilot['opponents'][name].values() for arm in pair.values()]
        cost[name] = sum(r['seconds'] for r in arms) / sum(len(r['scores']) for r in arms)
    calibration = pilot['wall_seconds'] + cold['wall_seconds']
    games_per_rotation = 4 * FAMILIES * len(ancestries)
    forecasts = {
        r: calibration + AUDIT_ALLOWANCE + TIMING_MULTIPLIER * games_per_rotation * (
            r * cost['heuristic'] + SECONDARY_ROTATIONS * (cost['variant'] + cost['helper'])
        )
        for r in PRIMARY_ROTATIONS
    }
    primary = next((r for r in PRIMARY_ROTATIONS if forecasts[r] <= WALL_SECONDS), None)
    require(primary is not None, 'No full confirmation fits the two-hour budget on the measured reference path')
    rotations = {'heuristic': primary, 'variant': SECONDARY_ROTATIONS, 'helper': SECONDARY_ROTATIONS}

    baseline = report['stats']['heuristic']['candidate']
    width = max(baseline['mean'] - baseline['lower95'], baseline['upper95'] - baseline['mean'])
    multiplier = max(len(plan['teams']['ids']) / FAMILIES,
                     report['stats']['heuristic']['paired_games'] / (games_per_rotation * primary / 2))
    conservative_hw = width * (multiplier ** 0.5)

    vc = _two_way_variance(plan, report)
    two_way_hw_by_r = {
        r: 1.96 * (((vc['var_own_family'] + vc['var_opp_family']) / FAMILIES)
                   + vc['var_residual'] / (FAMILIES * 6 * r)) ** 0.5
        for r in PRIMARY_ROTATIONS
    }
    asymptotic_two_way_hw = 1.96 * (((vc['var_own_family'] + vc['var_opp_family']) / FAMILIES) ** 0.5)

    forecast = {
        'wall_seconds': forecasts[primary],
        'calibration_seconds': calibration,
        'alternatives_wall_seconds': forecasts,
        'seconds_per_game': cost,
        'multiplier': TIMING_MULTIPLIER,
        'audit_allowance_seconds': AUDIT_ALLOWANCE,
        'conservative_family_scaled_half_width': conservative_hw,
        'two_way_variance_components': vc,
        'two_way_half_width_by_rotation': two_way_hw_by_r,
        'two_way_asymptotic_55_family_floor': asymptotic_two_way_hw,
    }
    require(conservative_hw <= STATISTICS['target_primary_half_width'],
            f'Conservative projected half-width {conservative_hw:.4f} exceeds ceiling {STATISTICS["target_primary_half_width"]}')
    return STATISTICS | {
        'ancestries': ancestries,
        'rotations': rotations,
        'wall_seconds': WALL_SECONDS,
        'games_by_opponent': {name: games_per_rotation * r for name, r in rotations.items()},
        'incomplete_game': 'Abort score assessment and preserve the scheduled technical failure',
    }, forecast


def schedule(teams: dict, planned: dict):
    return {
        name: {
            str(seed): [
                dict(row, opponent='heuristic' if name == 'helper' else name)
                for row in mirrored_contexts(seed, f'{SCHEMA}:{name}', teams['ids'], planned['rotations'][name])
            ]
            for seed in planned['ancestries']
        }
        for name in OPPONENTS
    }


def source_map():
    local = Path(__file__).resolve().relative_to(ROOT).as_posix()
    sources = import_closure(ROOT, (
        local,
        'scripts/selfplay_reference_env.js',
        'scripts/selfplay_reference_bridge.js',
        'scripts/selfplay_reference_channel_bridge.js',
        'scripts/selfplay_reference_checks.js',
        'scripts/selfplay_actions.js',
        'scripts/selfplay_knowledge.js',
    ))
    return {path: file_hash(ROOT / path) for path in sorted(sources)}


def prepare(out: Path, result_path: Path, audit_path: Path, pilot_audit_path: Path,
            floor_audit_path: Path) -> Path:
    started = time.perf_counter()
    require(not OPENING.exists(), 'The final confirmation has already been opened')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    supplement, prospective, cold, pilot, timing_plan = closed_evidence(result_path, audit_path, pilot_audit_path)
    planned, forecast = design(supplement, prospective, cold, pilot)
    parent, dex, _, work, pin = settings()
    device = parent['design']['device']
    require(work['build'] == timing_plan['engine'] and device == timing_plan['device'],
            'Confirmation must use the measured pinned reference build and device')
    _, model, _, _, ckpt_path = load_frozen_slot_v2(archive.checked(prospective['candidate_report']), device)
    version = behavior_version(model)
    require(version == timing_plan['learner'] and binding(ckpt_path) == prospective['candidate_checkpoint'],
            'Frozen NativeSlotPolicyV2 checkpoint changed')

    _, teams = final_panel(EXPOSURE, work, prospective)
    floor_audit = archive.strict_json(floor_audit_path)
    require(floor_audit['qualifies_for_final_confirmation'] is True and floor_audit['final_family_games'] == 0,
            'Expected audited OccupiedTargetHeuristic development floor')

    out = fresh_output(out)
    out.mkdir(parents=True)
    path = out / 'plan.json'
    plan = {
        'schema': SCHEMA,
        'regulation': REGULATION.doubles_format,
        'sources': source_map(),
        'inputs': {
            'prospective': binding(result_path),
            'audit': binding(audit_path),
            'pilot_audit': binding(pilot_audit_path),
            'development_floor_audit': binding(floor_audit_path),
            'exposure': binding(EXPOSURE),
            'dex': work['dex'],
            'work': pin,
            'engine': work['build'],
        },
        'runtime': runtime_fingerprint(parent['design']),
        'helper_runtime': helper_runtime(),
        'teams': teams,
        'design': planned,
        'forecast': forecast,
        'rows': schedule(teams, planned),
        'final_family_games': 0,
        'artifact': {
            'policy': version,
            'checkpoint': binding(ckpt_path),
            'model_sha256': prospective['candidate_model_sha256'],
            'device': device,
            'search': False,
            'selection': 'frozen NativeSlotPolicyV2 checkpoint with Panel 03 seeded action sampling across three paired P3BS comparator ancestries',
            'incumbent': prospective['incumbent'],
            'development_floor': {
                'policy': 'OccupiedTargetHeuristic',
                'panel02_heuristic_mean': floor_audit['stats']['heuristic']['candidate']['mean'],
                'panel02_variant_mean': floor_audit['stats']['variant']['candidate']['mean'],
                'panel02_helper_mean': floor_audit['stats']['helper']['candidate']['mean'],
            },
            'opponent_versions': {
                name: pilot['opponents'][name][str(planned['ancestries'][0])]['slot_v2']['opponent_version']
                for name in OPPONENTS
            },
        },
    }
    plan['preparation_seconds'] = time.perf_counter() - started
    require(forecast['wall_seconds'] + plan['preparation_seconds'] <= WALL_SECONDS, 'Final plan exceeds local budget')
    write_json(path, plan)
    return path


def execute(out: Path, path: Path, approved_sha: str) -> Path:
    started = time.perf_counter()
    require(not OPENING.exists(), 'The final confirmation has already been opened')
    require(file_hash(path) == approved_sha, 'Opening the final panel requires the approved exact plan SHA-256')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    plan = archive.strict_json(path)
    require(plan['schema'] == SCHEMA and plan['regulation'] == REGULATION.doubles_format
            and plan['final_family_games'] == 0 and plan['sources'] == source_map(),
            'Frozen confirmation plan changed')
    inputs, artifact = plan['inputs'], plan['artifact']
    supplement, prospective, cold, pilot, timing_plan = closed_evidence(
        *(archive.checked(inputs[key]) for key in ('prospective', 'audit', 'pilot_audit'))
    )
    planned, forecast = design(supplement, prospective, cold, pilot)
    parent, dex, corpora, work, pin = settings()
    device = parent['design']['device']
    require(plan['design'] == planned and plan['forecast']['wall_seconds'] == forecast['wall_seconds']
            and work['build'] == inputs['engine'] == timing_plan['engine'] and inputs['work'] == pin
            and work['dex'] == inputs['dex'] and runtime_fingerprint(parent['design']) == plan['runtime']
            and helper_runtime() == plan['helper_runtime'] and device == artifact['device'],
            'Confirmed reference runtime, scope or hypothesis changed')
    final, teams = final_panel(archive.checked(inputs['exposure']), work, prospective)
    require(teams == plan['teams'] and schedule(teams, planned) == plan['rows'], 'Sealed final schedule changed')
    require(artifact['search'] is False and artifact['incumbent'] == prospective['incumbent'], 'Artifact binding changed')

    pk, model, layout, _, ckpt_path = load_frozen_slot_v2(archive.checked(prospective['candidate_report']), device)
    require(behavior_version(model) == artifact['policy'] == timing_plan['learner']
            and binding(ckpt_path) == artifact['checkpoint'],
            'Confirmation policy changed')
    for seed, receipt in artifact['incumbent'].items():
        require(archive.checked(receipt) == checkpoint_path(int(seed), 'final'), 'Comparator checkpoint changed')

    work = add_final_scope(work, final, teams)
    corpora = corpora | {'final': final}
    _, accepted, _, _ = assets()
    fast_path.enable()
    out = fresh_output(out)
    out.mkdir(parents=True)
    deadline = started + WALL_SECONDS - forecast['calibration_seconds'] - plan['preparation_seconds'] - 120

    with OPENING.open('xb') as file:
        file.write(canonical_bytes({
            'plan': binding(path),
            'output': str(out),
            'opened_unix': time.time(),
            'families_exposed': len(teams['ids']),
        }) + b'\n')
        file.flush()
        os.fsync(file.fileno())

    stats, outcomes, receipts = {}, {}, {}
    total_games = 0
    power_hold = _set_power_hold(True)
    try:
        for name in OPPONENTS:
            folder = out / name
            folder.mkdir()
            values = {}
            for seed, rows in plan['rows'][name].items():
                arm = folder / seed
                arm.mkdir()
                models, _, _ = stage_models(parent, accepted, int(seed), 'final')
                pools.typeless(models)
                cand = play_slot_v2(arm / 'slot_v2', rows, work, pin, corpora, dex, name, deadline,
                                    pk=pk, model=model, layout=layout, purpose='final')
                inc = play_p3bs(arm / 'p3bs', rows, work, pin, corpora, dex, name, deadline,
                                model=models['learner'], purpose='final')
                require(cand['opponent_version'] == inc['opponent_version'] == artifact['opponent_versions'][name],
                        'Opponent version drifted during confirmation')
                values[seed] = {'filtered': cand, 'p3bs': inc}
                total_games += 2 * len(rows)
                print(f'{seed} vs {name}: slot_v2 {100*np.mean(cand["scores"]):.1f}%, '
                      f'P3BS {100*np.mean(inc["scores"]):.1f}% (elapsed {time.perf_counter()-started:.0f}s)', flush=True)
            write_json(folder / 'scores.json', values)
            receipts[name] = binding(folder / 'scores.json')
            # _analysis expects plan['rows'] to be per-seed rows for the current opponent.
            opp_plan = {'teams': teams, 'rows': plan['rows'][name], 'design': planned}
            stats[name] = _analysis(values, opp_plan)
            outcomes[name] = grouped_scores(values, plan['rows'][name], teams)

        gates = {
            'primary_absolute': stats['heuristic']['candidate']['lower95'] > planned['minimum_primary_lower'],
            'primary_paired': stats['heuristic']['paired']['lower95'] > planned['minimum_paired_lower'],
            'variant_secondary': stats['variant']['paired']['lower95'] >= planned['secondary_lower'],
            'helper_secondary': stats['helper']['paired']['lower95'] >= planned['secondary_lower'],
        }
        report_path = out / 'report.json'
        write_json(report_path, {
            'plan': binding(path),
            'opening': binding(OPENING),
            'scores': receipts,
            'stats': stats,
            'grouped_outcomes': outcomes,
            'gates': gates,
            'confirmed': all(gates.values()),
            'final_family_games': total_games,
            'power_hold': power_hold,
            'wall_seconds': time.perf_counter() - started,
        })
        return report_path
    finally:
        _set_power_hold(False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    prep = sub.add_parser('prepare')
    prep.add_argument('--out', type=Path, required=True)
    prep.add_argument('--prospective', type=Path, default=ROOT / 'tmp/m4-goal-slot-v2-panel03-01/report.json')
    prep.add_argument('--audit', type=Path, default=ROOT / 'tmp/m4-goal-slot-v2-panel03-audit-01.json')
    prep.add_argument('--pilot-audit', type=Path, default=ROOT / 'tmp/m6-goal-slot-v2-timing-audit-03/report.json')
    prep.add_argument('--floor-audit', type=Path, default=ROOT / 'tmp/m4-goal-occupied-panel02-audit-01.json')
    exe = sub.add_parser('execute')
    exe.add_argument('--out', type=Path, required=True)
    exe.add_argument('--plan', type=Path, required=True)
    exe.add_argument('--approved-plan-sha256', type=str, required=True)
    args = parser.parse_args()
    if args.action == 'prepare':
        print(prepare(args.out, args.prospective, args.audit, args.pilot_audit, args.floor_audit), flush=True)
    else:
        print(execute(args.out, args.plan, args.approved_plan_sha256), flush=True)
