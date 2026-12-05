"""Reproduce frozen occupied-target choices in a staged pinned Showdown build."""

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION  # noqa: E402
from src.doubles.selfplay.diverse_opponents import JointHeuristic  # noqa: E402
from src.doubles.selfplay.diverse_projector import Projector  # noqa: E402
from src.doubles.selfplay.occupied_target_policy import OccupiedTargetHeuristic  # noqa: E402
from src.doubles.selfplay.provenance import digest, file_hash, write_json  # noqa: E402
from src.doubles.selfplay.reference_env import ReferencePool  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402


def runtime():
    node = shutil.which('node')
    require(node is not None, 'Node is required by pinned Showdown')
    packages = ('certifi', 'numpy', 'psutil', 'python-dotenv', 'scipy', 'torch')
    return {'python': sys.version.split()[0], 'node': subprocess.check_output([node, '--version'], text=True).strip(),
            'packages': {name: version(name) for name in packages}}


def replay(pool, fixture, projector, policies):
    key, mode = fixture['id'], fixture['row']['mode']
    row = fixture['row']
    require(fixture['boundaries'] > 0, 'A complete reference fixture is required')
    teams = [[team[i] for i in order] for team, order in zip(fixture['teams'], row['permutations'], strict=True)]
    views = pool.reset(key, teams, row['seed'], information_mode=mode)
    seen = [[], []]
    owners = [policies['opponent'], policies['opponent']]
    owners[row['learner_side']] = policies['candidate']
    for boundary in range(fixture['boundaries']):
        choices = []
        for side, view in enumerate(views):
            if not view.request.requires_action:
                choices.append(None)
                continue
            actor = projector({'observation': view.observation.data, 'request': view.request.data})
            choice = owners[side].decision(actor)
            if actor.phase == 'preview':
                order = {'order': [f'r{i}' for i in actor.preview_orders[choice.candidate].tolist()]}
            else:
                order = {'codes': actor.pairs[choice.candidate].tolist()}
            choices.append({'decision_id': str(actor.revision)} | order)
            seen[side].append({'boundary': boundary, 'phase': actor.phase, 'candidate': choice.candidate,
                               'version': choice.version, 'actor_sha256': digest(actor.as_json())})
        outcome = pool.step(key, choices)
        require(outcome['accepted'], 'An archived release fixture rejected a choice')
        views = [type(view).from_json(value) for view, value in zip(views, outcome['views'], strict=True)]
        require(all(v.request.data['phase'] == 'terminal' for v in views) == (boundary+1 == fixture['boundaries']),
                'The reference battle length changed')
    require(seen == fixture['trace'] and outcome['rewards'] == fixture['rewards'], 'Saved reference trace did not reproduce')
    pool.call({'op': 'close', 'id': key})
    return {'id': key, 'sheet': mode, 'boundaries': fixture['boundaries'], 'rewards': outcome['rewards'],
            'actor_decisions': sum(map(len, seen)), 'trace_sha256': digest(seen)}


def run(out):
    manifest = json.loads((ROOT/'bundle.json').read_text(encoding='utf-8'))
    require(manifest['schema'] == 'occupied-target-replay-v1' and manifest['regulation'] == REGULATION.doubles_format
            and manifest['runtime'] == runtime(), 'Replay dependencies or regulation differ from the release')
    require(all(file_hash(ROOT/name) == sha for name, sha in manifest['files'].items()), 'Release source or fixture changed')
    engine = json.loads((ROOT/'engine.json').read_text(encoding='utf-8'))
    engine_root = ROOT/'engine'
    require(engine['runtime_tree']['tree_sha256'] == manifest['engine_tree_sha256'], 'Release simulator changed')
    engine['runtime_tree']['root'] = str(engine_root)
    engine['loaded_modules'] = [str(engine_root/name) for name in engine['loaded_modules']]
    out.mkdir(parents=True, exist_ok=False)
    local_manifest = out/'engine-runtime.json'
    write_json(local_manifest, engine)
    dex = json.loads((ROOT/'dex.json').read_text(encoding='utf-8'))
    rule, opponent = OccupiedTargetHeuristic(dex), JointHeuristic(dex)
    opponent.types.setdefault('???', {})
    require((rule.version, opponent.version) == (manifest['policy'], manifest['opponent']), 'Release policy identity changed')
    fixtures = json.loads((ROOT/'fixtures.json').read_text(encoding='utf-8'))
    projector = Projector(dex)
    with ReferencePool(engine_root, local_manifest) as pool:
        results = [replay(pool, fixture, projector, {'candidate': rule, 'opponent': opponent}) for fixture in fixtures]
    report = out/'report.json'
    write_json(report, {'bundle_sha256': file_hash(ROOT/'bundle.json'), 'policy': rule.version,
                        'replays': results, 'engine_tree_sha256': engine['runtime_tree']['tree_sha256']})
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(run(args.out))
