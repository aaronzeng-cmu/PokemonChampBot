"""Stage the frozen rule with a portable reference engine and spent-team replay fixtures."""

import argparse
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION  # noqa: E402
from scripts.replay_occupied_target_policy import runtime  # noqa: E402
from scripts.selfplay_m4_long_ppo import reserved  # noqa: E402
from scripts.selfplay_native_teacher import settings  # noqa: E402
from src.doubles.selfplay import archival_contract as archive, experiment_storage as storage, fast_path  # noqa: E402
from src.doubles.selfplay.campaign_preparation import fresh_output  # noqa: E402
from src.doubles.selfplay.corpus import verify_engine_manifest  # noqa: E402
from src.doubles.selfplay.provenance import digest, file_hash, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402
from src.doubles.selfplay.validation_sources import import_closure  # noqa: E402


REPLAY_SOURCE = ('scripts/replay_occupied_target_policy.py', 'scripts/selfplay_reference_bridge.js',
                 'scripts/selfplay_reference_env.js', 'scripts/selfplay_actions.js', 'scripts/selfplay_knowledge.js')


def copy_checked(source, target, sha):
    require(file_hash(source) == sha, f'File changed before staging: {source.name}')
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    require(file_hash(target) == sha, f'Staged copy differs: {target.name}')


def engine_bundle(root, build):
    original = Path(build['engine_root']).resolve()
    engine_manifest = Path(build['engine']['manifest_path']).resolve()
    pin = verify_engine_manifest(engine_manifest, original)
    engine = archive.strict_json(engine_manifest)
    require(file_hash(original/'config/config.js') == file_hash(original/'config/config-example.js'),
            'Replay engine packaging requires the upstream example server configuration')
    for row in engine['runtime_tree']['files']:
        relative = Path(row['path'])
        source = (original/relative).resolve()
        require(source.is_relative_to(original) and relative.parts[0] not in ('.git', '.env'), 'Foreign engine file')
        copy_checked(source, root/'engine'/relative, row['sha256'])
    if (original/'LICENSE').is_file():
        copy_checked(original/'LICENSE', root/'engine/LICENSE', file_hash(original/'LICENSE'))
    relocated = {key: engine[key] for key in ('actual', 'runtime_tree', 'pin_discrepancies', 'loaded_modules')}
    relocated['runtime_tree']['root'] = 'engine'
    relocated['loaded_modules'] = [Path(path).resolve().relative_to(original).as_posix() for path in engine['loaded_modules']]
    relocated['rebuild'] = {'mismatches': []}
    write_json(root/'engine.json', relocated)
    return pin['tree_sha256']


def fixtures(cold, pilot, plan, teams, corpus):
    result = []
    for seed, receipt in cold['replays']['heuristic'].items():
        rows = plan['rows'][seed]
        sample = [dict(next(row for row in rows if row['mode'] == mode), opponent='heuristic')
                  for mode in ('cts', 'ots')]
        folder = archive.checked(receipt).parent
        indexes = storage.checked_index(folder, sample)
        games = storage.read_batch(folder, sample, indexes)
        for row, game in zip(sample, games, strict=True):
            require('reference_corrections' not in game and game['boundaries'] > 0,
                    'A committed uncorrected reference fixture is required')
            traces = [[{'boundary': step['boundary'], 'phase': step['phase'], 'candidate': step['candidate'],
                        'version': step['policy_version'], 'actor_sha256': digest(step['actor'])} for step in stream]
                      for stream in game['trajectories']]
            packed = [corpus.runtime_team(teams['ids'][i]) for i in row['teams']]
            result.append({'id': f'{seed}-{row["mode"]}', 'row': row, 'teams': packed, 'boundaries': game['boundaries'],
                           'rewards': game['rewards'], 'trace': traces})
    require(len(result) == 6 and all(arm['filtered']['policy_version'] == plan['learner']
                                    for arm in pilot['opponents']['heuristic'].values()), 'Mismatch in audited rule fixtures')
    return result


def build(out, cold_report, confirmation=None):
    fast_path.enable()
    cold = archive.strict_json(cold_report)
    pilot = archive.strict_json(archive.checked(cold['pilot']))
    plan = archive.strict_json(archive.checked(pilot['plan']))
    prior = archive.strict_json(archive.checked(plan['spent_scope']))
    teams = prior['teams']
    aliases, excluded = reserved()
    require(cold['final_family_games'] == pilot['final_family_games'] == 0
            and aliases.isdisjoint(teams['families'].values()) and excluded.isdisjoint(teams['ids'])
            and all(file_hash(ROOT/path) == sha for path, sha in plan['sources'].items()),
            'A previously audited spent-family fixture is required')
    _, _, corpora, work, _ = settings()
    require(work['build'] == plan['engine'], 'Replay engine differs from the timing proof')
    source = import_closure(ROOT, REPLAY_SOURCE)
    out = fresh_output(out)
    out.mkdir(parents=True)
    fixed = {name: file_hash(ROOT/name) for name in sorted(source)}
    for name, sha in fixed.items():
        copy_checked(ROOT/name, out/name, sha)
    dex = archive.checked(work['dex'])
    copy_checked(dex, out/'dex.json', work['dex']['sha256'])
    engine_tree = engine_bundle(out, archive.strict_json(archive.checked(work['build'])))
    write_json(out/'fixtures.json', fixtures(cold, pilot, plan, teams, corpora['train']))
    status = 'spent-family-replay-fixture'
    files = ['dex.json', 'engine.json', 'fixtures.json']
    if confirmation is not None:
        report = archive.strict_json(confirmation)
        release_plan = archive.strict_json(archive.checked(report['plan']))
        require(report['battle_gates_pass'] is True and report['final_family_games'] > 0
                and release_plan['inputs']['engine'] == plan['engine']
                and release_plan['inputs']['dex'] == work['dex'] and release_plan['artifact']['policy'] == plan['learner']
                and all(fixed[name] == release_plan['sources'][name] for name in fixed.keys() & release_plan['sources'].keys()),
                'A successful confirmation of the bundled policy is required')
        write_json(out/'score-report.json', {key: report[key] for key in ('statistics', 'screens', 'final_family_games',
                                                                        'technical_failures', 'wall_seconds_with_calibration')})
        files.append('score-report.json')
        status = 'confirmed-reference-policy'
    write_json(out/'bundle.json', {'schema': 'occupied-target-replay-v1', 'status': status,
                                  'regulation': REGULATION.doubles_format, 'policy': plan['learner'],
                                  'opponent': next(iter(pilot['opponents']['heuristic'].values()))['filtered']['opponent_version'],
                                  'engine_tree_sha256': engine_tree, 'runtime': runtime(), 'search': False,
                                  'team_protocol': 'Exact saved rosters with fixed physical orders, seeds and player-only sheet views',
                                  'files': fixed | {name: file_hash(out/name) for name in files}})
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--cold-report', type=Path, required=True)
    parser.add_argument('--confirmation', type=Path)
    args = parser.parse_args()
    print(build(args.out, args.cold_report, args.confirmation))
