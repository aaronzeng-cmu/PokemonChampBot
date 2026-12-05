"""Freeze and run the one pinned-reference confirmation of the occupied-target rule."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import os
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION  # noqa: E402
from config.settings import BATTLE_HELPER_DEX_PATH  # noqa: E402
from scripts import selfplay_m3_pools as pools  # noqa: E402
from scripts.selfplay_m4_long_ppo import reserved  # noqa: E402
from scripts.selfplay_native_teacher import settings  # noqa: E402
from scripts.selfplay_occupied_reference_audit import ARMS, audit_arm  # noqa: E402
from scripts.selfplay_occupied_reference_bench import OPPONENTS, play  # noqa: E402
from scripts.selfplay_occupied_targets import _analysis  # noqa: E402
from src.battle_helper.engine.client import ChampionsEngine  # noqa: E402
from src.doubles.selfplay import archival_contract as archive, fast_path  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output  # noqa: E402
from src.doubles.selfplay.competence_assets import checkpoint_path, stage_models  # noqa: E402
from src.doubles.selfplay.diverse_design import runtime_fingerprint  # noqa: E402
from src.doubles.selfplay.diverse_scope import SplitCorpus, eligible  # noqa: E402
from src.doubles.selfplay.evaluation_schedule import mirrored_contexts  # noqa: E402
from src.doubles.selfplay.occupied_target_policy import OccupiedTargetHeuristic  # noqa: E402
from src.doubles.selfplay.preview_study import assets  # noqa: E402
from src.doubles.selfplay.provenance import canonical_bytes, file_hash, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402
from src.doubles.selfplay.validation_sources import import_closure  # noqa: E402


SCHEMA = 'm6-occupied-reference-confirmation-v1'
OPENING = ROOT/'tmp/selfplay-m6-final-opening.json'
EXPOSURE = ROOT/'tmp/selfplay-p3bt-proposal-01/run-manifest.json'
FAMILIES = 55
WALL_SECONDS = 7200
AUDIT_ALLOWANCE = 660
TIMING_MULTIPLIER = 1.12
PRIMARY_ROTATIONS = (12, 10, 8, 6)
SECONDARY_ROTATIONS = 4
STATISTICS = {'minimum_primary_lower': .5, 'minimum_paired_lower': 0, 'secondary_lower': -.05,
              'bootstrap_seed': 2026112906, 'bootstrap_draws': 10000, 'target_primary_half_width': .02}


def closed_evidence(supplement, audit, pilot_audit):
    result = archive.strict_json(supplement)
    verified = archive.strict_json(audit)
    plan = archive.strict_json(archive.checked(result['plan']))
    require(result['qualifies_for_final_confirmation'] is True and all(result['screens'].values())
            and verified['report'] == binding(supplement)
            and verified['original_scores'] == result['stats']['heuristic']
            and verified['games'] == result['panel_games_played']
            and verified['reproduced_screens'] == result['screens'] and result['final_family_games'] == 0,
            'Independently audited prospective qualification is required')
    cold = archive.strict_json(pilot_audit)
    pilot = archive.strict_json(archive.checked(cold['pilot']))
    timing_plan = archive.strict_json(archive.checked(pilot['plan']))
    require(cold['replayed_games'] == 18 and cold['final_family_games'] == pilot['final_family_games'] == 0
            and all(item['queries'] == 0 for item in cold['damage_fallbacks'])
            and timing_plan['learner'] == plan['learner_version'] and timing_plan['incumbent'] == plan['incumbent']
            and all(file_hash(ROOT/path) == sha for path, sha in (timing_plan['sources'] | plan['sources']).items()),
            'The exact candidate, comparators and pinned reference replay must qualify')
    return result, plan, cold, pilot, timing_plan


def final_panel(exposure_path, work, supplement_plan):
    """Select one eligible representative per unseen family using the frozen metadata."""
    historical = archive.manifest(exposure_path)
    require(historical['build'] == work['build'], 'Reference build differs from the exposure ledger')
    old_pool = historical['pool']
    corpora_pin = old_pool['corpora']['final']
    build = archive.manifest(archive.checked(work['build']))
    final = SplitCorpus(archive.checked(corpora_pin), corpora_pin['sha256'], build['engine']['tree_sha256'], 'final')
    aliases, excluded_teams = reserved()
    excluded = (set(old_pool['previously_exposed_family_ids']) | set(aliases)
                | {row['family_id'] for row in old_pool['teams'].values()}
                | set(supplement_plan['teams']['families'].values()))
    allowed, skipped = eligible(final)
    keys = sorted((final.team(team)['family_id'], team) for team in allowed if team not in excluded_teams)
    representatives = {}
    for family, team in keys:
        if family not in excluded:
            representatives.setdefault(family, team)
    require(len(representatives) == FAMILIES, 'The current exposure ledger must yield exactly 55 eligible families')
    team_ids = list(representatives.values())
    return final, {'ids': team_ids, 'families': {team: family for family, team in representatives.items()},
                   'metadata_ineligible_teams': len(skipped), 'exposure_ledger_families': len(excluded),
                   'representative_rule': 'Lowest team ID with six unique species and a valid pinned runtime team'}


def design(report, plan, cold, pilot):
    ancestries = plan['design']['ancestries']
    cost = {}
    for name in OPPONENTS:
        arms = [arm for pair in pilot['opponents'][name].values() for arm in pair.values()]
        cost[name] = sum(r['seconds'] for r in arms)/sum(len(r['scores']) for r in arms)
    calibration = pilot['wall_seconds'] + cold['wall_seconds']
    games_per_rotation = 4*FAMILIES*len(ancestries)
    forecasts = {r: calibration+AUDIT_ALLOWANCE+TIMING_MULTIPLIER*games_per_rotation*(
        r*cost['heuristic']+SECONDARY_ROTATIONS*(cost['variant']+cost['helper'])) for r in PRIMARY_ROTATIONS}
    primary = next((r for r in PRIMARY_ROTATIONS if forecasts[r] <= WALL_SECONDS), None)
    require(primary is not None, 'No full confirmation fits the two-hour budget on the measured reference path')
    rotations = {'heuristic': primary, 'variant': SECONDARY_ROTATIONS, 'helper': SECONDARY_ROTATIONS}
    baseline = report['stats']['heuristic']['candidate']
    width = max(baseline['mean']-baseline['lower95'], baseline['upper95']-baseline['mean'])
    # The family-only scale is the conservative projection when more rotations reduce within-family noise.
    multiplier = max(len(plan['teams']['ids'])/FAMILIES,
                     report['stats']['heuristic']['paired_games']/(games_per_rotation*primary/2))
    forecast = {'wall_seconds': forecasts[primary], 'calibration_seconds': calibration, 'alternatives': forecasts,
                'seconds_per_game': cost, 'multiplier': TIMING_MULTIPLIER,
                'audit_allowance_seconds': AUDIT_ALLOWANCE,
                'half_width_at_development_variability': width*multiplier**.5}
    require(forecast['half_width_at_development_variability'] <= STATISTICS['target_primary_half_width'],
            'The measured confirmation budget misses its precision target')
    return STATISTICS | {'ancestries': ancestries, 'rotations': rotations, 'wall_seconds': WALL_SECONDS,
                         'games_by_opponent': {name: games_per_rotation*r for name, r in rotations.items()},
                         'incomplete_game': 'Abort score assessment and preserve the scheduled technical failure'}, forecast


def schedule(teams, planned):
    return {name: {str(seed): [dict(row, opponent='heuristic' if name == 'helper' else name) for row in
                               mirrored_contexts(seed, f'{SCHEMA}:{name}', teams['ids'], planned['rotations'][name])]
                   for seed in planned['ancestries']} for name in OPPONENTS}


def source_map():
    local = Path(__file__).resolve().relative_to(ROOT).as_posix()
    sources = import_closure(ROOT, (local, 'scripts/selfplay_reference_env.js',
                                    'scripts/selfplay_reference_bridge.js', 'scripts/selfplay_reference_checks.js',
                                    'scripts/selfplay_actions.js', 'scripts/selfplay_knowledge.js'))
    return {path: file_hash(ROOT/path) for path in sorted(sources)}


def helper_runtime():
    engine = ChampionsEngine()
    try:
        return {'format': engine.format_id, 'dex': binding(BATTLE_HELPER_DEX_PATH),
                'worker_and_showdown_dist_sha256': engine.version.content_sha256}
    finally:
        engine.close()


def prepare(out, result, audit, pilot_audit):
    started = time.perf_counter()
    require(not OPENING.exists(), 'The final confirmation has already been opened')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    supplement, prospective, cold, pilot, timing_plan = closed_evidence(result, audit, pilot_audit)
    planned, forecast = design(supplement, prospective, cold, pilot)
    parent, dex, _, work, pin = settings()
    require(work['build'] == timing_plan['engine'], 'Confirmation must use the measured pinned reference build')
    _, teams = final_panel(EXPOSURE, work, prospective)
    out = fresh_output(out)
    out.mkdir(parents=True)
    path = out/'plan.json'
    plan = {'schema': SCHEMA, 'regulation': REGULATION.doubles_format, 'sources': source_map(),
            'inputs': {'prospective': binding(result), 'audit': binding(audit), 'pilot_audit': binding(pilot_audit),
                       'exposure': binding(EXPOSURE), 'dex': work['dex'], 'work': pin, 'engine': work['build']},
            'runtime': runtime_fingerprint(parent['design']), 'helper_runtime': helper_runtime(),
            'teams': teams, 'design': planned, 'forecast': forecast,
            'rows': schedule(teams, planned), 'final_family_games': 0,
            'artifact': {'policy': OccupiedTargetHeuristic(dex).version, 'search': False,
                         'selection': 'one deterministic rule shared across three paired comparator ancestries',
                         'incumbent': prospective['incumbent'],
                         'opponent_versions': {name: pilot['opponents'][name][str(planned['ancestries'][0])]['filtered']['opponent_version']
                                               for name in OPPONENTS}}}
    require(plan['artifact']['policy'] == prospective['learner_version'], 'Qualified policy changed')
    plan['preparation_seconds'] = time.perf_counter()-started
    require(forecast['wall_seconds']+plan['preparation_seconds'] <= WALL_SECONDS, 'Final plan exceeds local budget')
    write_json(path, plan)
    return path


def add_final_scope(work, final, teams):
    pool = work['pool']
    chosen = {team: {'split': 'final', 'family_id': teams['families'][team], 'binding': final.binding(team)}
              for team in teams['ids']}
    require(set(chosen).isdisjoint(pool['teams']), 'Final and development scopes overlap')
    return work | {'pool': pool | {'selected': pool['selected'] | {'final': teams['ids']},
                                  'corpora': pool['corpora'] | {'final': binding(final.path)},
                                  'teams': pool['teams'] | chosen}}


def grouped_scores(values, rows_by_ancestry, teams):
    tallies = defaultdict(lambda: defaultdict(Counter))
    for seed, arms in values.items():
        for name, arm in arms.items():
            for row, score in zip(rows_by_ancestry[seed], arm['scores'], strict=True):
                side = row['learner_side']
                family = teams['families'][teams['ids'][row['teams'][side]]]
                result = 'wins' if score == 1 else 'draws' if score == .5 else 'losses'
                for scope in (f'ancestry:{seed}', f'player:p{side+1}', f'sheet:{row["mode"]}', f'family:{family}'):
                    tallies[scope][name][result] += 1
    return {scope: {arm: dict.fromkeys(('wins', 'draws', 'losses'), 0) | counts for arm, counts in arms.items()}
            for scope, arms in tallies.items()}


def execute(out, path, approved_sha):
    started = time.perf_counter()
    require(not OPENING.exists(), 'The final confirmation has already been opened')
    require(file_hash(path) == approved_sha, 'Opening the final panel requires the approved exact plan SHA-256')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    plan = archive.strict_json(path)
    require(plan['schema'] == SCHEMA and plan['regulation'] == REGULATION.doubles_format
            and plan['final_family_games'] == 0 and plan['sources'] == source_map(), 'Frozen confirmation plan changed')
    inputs, artifact = plan['inputs'], plan['artifact']
    supplement, prospective, cold, pilot, timing_plan = closed_evidence(
        *(archive.checked(inputs[key]) for key in ('prospective', 'audit', 'pilot_audit')))
    planned, forecast = design(supplement, prospective, cold, pilot)
    parent, dex, corpora, work, pin = settings()
    require(plan['design'] == planned and plan['forecast']['wall_seconds'] == forecast['wall_seconds']
            and work['build'] == inputs['engine'] == timing_plan['engine'] and inputs['work'] == pin
            and work['dex'] == inputs['dex'] and runtime_fingerprint(parent['design']) == plan['runtime']
            and helper_runtime() == plan['helper_runtime'],
            'Confirmed reference runtime, scope or hypothesis changed')
    final, teams = final_panel(archive.checked(inputs['exposure']), work, prospective)
    require(teams == plan['teams'] and schedule(teams, planned) == plan['rows'], 'Sealed final schedule changed')
    require(artifact['search'] is False and artifact['incumbent'] == prospective['incumbent'], 'Artifact binding changed')
    rule = OccupiedTargetHeuristic(dex)
    require(rule.version == artifact['policy'] == prospective['learner_version'], 'Confirmation policy changed')
    for seed, receipt in artifact['incumbent'].items():
        require(archive.checked(receipt) == checkpoint_path(int(seed), 'final'), 'Comparator checkpoint changed')
    work = add_final_scope(work, final, teams)
    corpora = corpora | {'final': final}
    _, accepted, _, _ = assets()
    fast_path.enable()
    out = fresh_output(out)
    out.mkdir(parents=True)
    deadline = started+WALL_SECONDS-forecast['calibration_seconds']-plan['preparation_seconds']-120
    with OPENING.open('xb') as file:
        file.write(canonical_bytes({'plan': binding(path), 'output': str(out), 'opened_unix': time.time(),
                                   'families_exposed': len(teams['ids'])})+b'\n')
        file.flush()
        os.fsync(file.fileno())
    stats, outcomes, receipts = {}, {}, {}
    try:
        for name in OPPONENTS:
            folder = out/name
            folder.mkdir()
            values, coverage = {}, {arm: Counter() for arm in ARMS}
            for seed, rows in plan['rows'][name].items():
                arm = folder/seed
                arm.mkdir()
                models, _, _ = stage_models(parent, accepted, int(seed), 'final')
                pools.typeless(models)
                common = (rows, work, pin, corpora, dex, name, deadline)
                values[seed] = {'filtered': play(arm/'filtered', *common, rule=rule, purpose='final'),
                                'p3bs': play(arm/'p3bs', *common, model=models['learner'], purpose='final')}
                for role, record in values[seed].items():
                    require(record['opponent_version'] == artifact['opponent_versions'][name], 'Opponent changed')
                    _, counts = audit_arm(arm/role/'games', rows, record)
                    coverage[role].update(counts)
                print(f'{name} {seed}: {len(rows)} final reference pairs', flush=True)
            write_json(folder/'scores.json', values)
            receipts[name] = binding(folder/'scores.json')
            stats[name] = _analysis(values, {'teams': teams, 'rows': plan['rows'][name], 'design': planned})
            outcomes[name] = {'coverage': coverage, 'groups': grouped_scores(values, plan['rows'][name], teams)}
    except Exception as exc:
        write_json(out/'technical-stop.json', {'plan': binding(path), 'opening': binding(OPENING),
                                              'failure': type(exc).__name__, 'detail': str(exc), 'verdict': 'incomplete'})
        raise
    primary = stats['heuristic']
    screens = {'absolute': primary['candidate']['lower95'] > planned['minimum_primary_lower'],
               'paired': primary['paired']['lower95'] > planned['minimum_paired_lower']}
    screens.update({name: stats[name]['paired']['lower95'] >= planned['secondary_lower']
                    for name in ('variant', 'helper')})
    seconds = forecast['calibration_seconds']+plan['preparation_seconds']+time.perf_counter()-started
    path_report = out/'report.json'
    write_json(path_report, {'plan': binding(path), 'opening': binding(OPENING), 'statistics': stats, 'scores': receipts,
                             'outcomes': outcomes, 'technical_failures': 0, 'screens': screens,
                             'battle_gates_pass': all(screens.values()), 'wall_seconds_with_calibration': seconds,
                             'final_family_games': sum(planned['games_by_opponent'].values())})
    return path_report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest='action', required=True)
    freeze = command.add_parser('prepare')
    for option in ('out', 'result', 'audit', 'pilot-audit'):
        freeze.add_argument('--'+option, type=Path, required=True)
    run = command.add_parser('run')
    run.add_argument('--out', type=Path, required=True)
    run.add_argument('--plan', type=Path, required=True)
    run.add_argument('--approved-sha', required=True)
    args = parser.parse_args()
    print(prepare(args.out, args.result, args.audit, args.pilot_audit) if args.action == 'prepare'
          else execute(args.out, args.plan, args.approved_sha), flush=True)
