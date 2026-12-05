"""Pin statistical replay independently of archive-only byte decoding.

Older archives did not copy every transitive statistical dependency. The new
reviewed replay contract explicitly supplies those historical fingerprints;
available original run bindings must agree as well. No archive code is loaded.
"""
from pathlib import Path
import platform
import numpy
import scipy

from .closed_driver import strict_json
from .provenance import file_hash

ROOT = Path(__file__).resolve().parents[3]
CONTRACT = 'config/selfplay/archive_statistics_replay.json'
DEPENDENCIES = (
    'src/doubles/selfplay/campaign_statistics.py',
    'src/doubles/selfplay/effects_statistics.py',
    'src/doubles/selfplay/mechanics_statistics.py',
    'src/doubles/selfplay/rare_protect_gate.py',
    'src/doubles/selfplay/integer_law.py',
    'src/doubles/selfplay/closed_driver.py',
    'src/doubles/selfplay/provenance.py',
    'src/doubles/selfplay/campaign_preparation.py',
    'scripts/audit_selfplay_admission.py',
    'config/regulation.py',
    'config/selfplay/campaign_statistics.json',
    'config/selfplay/rare_protect_replacement.json',
    'config/selfplay/coverage_statistics.json',
    'config/selfplay/mechanics_statistics.json',
    'config/selfplay/effects_statistics.json',
    'config/selfplay/moonblast_statistics.json',
    'config/selfplay/conditional_chance.json',
)
SOURCES = DEPENDENCIES + (CONTRACT, 'src/doubles/selfplay/archive_statistics_contract.py')


def runtime():
    return {'python': platform.python_version(), 'scipy': scipy.__version__,
            'numpy': numpy.__version__}


def pinned_dependencies(original_runs):
    """Check current code before sampling, without following provenance aliases."""
    spec = strict_json(ROOT / CONTRACT)
    if (spec['schema'] != 'reviewed-archive-statistical-consumer-v1'
            or set(spec['dependencies']) != set(DEPENDENCIES)
            or spec['runtime'] != runtime()
            or spec['admission_campaign_allowed'] is not False):
        raise ValueError('Statistical replay contract/runtime drift')
    hashes = {}
    for name in DEPENDENCIES:
        actual = file_hash(ROOT / name)
        if actual != spec['dependencies'][name]:
            raise ValueError('Pinned statistical implementation changed: ' + name)
        hashes[name] = actual
    if not original_runs:
        raise ValueError('Original statistical source bindings required')
    supplemented = set()
    for original in original_runs:
        # This primary sampler was recorded by every supported campaign run.
        if 'source/src/doubles/selfplay/campaign_statistics.py' not in original['artifacts']:
            raise ValueError('Original campaign sampler binding missing')
        for name, sha in hashes.items():
            record = original['artifacts'].get('source/' + name)
            if record is None:
                supplemented.add(name)
            elif record['sha256'] != sha:
                raise ValueError('Archive statistical source differs from replay contract: ' + name)
    return {'contract_sha256': file_hash(ROOT / CONTRACT), 'runtime': runtime(),
            'dependencies': hashes, 'historical_bindings_supplemented': sorted(supplemented)}
