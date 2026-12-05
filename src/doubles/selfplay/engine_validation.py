"""Production engine verification using one fresh inventory per call.

The P2-pinned corpus validator stays byte-identical. Share its original producer
inventory specification and verify full membership, containment and contents;
reuse only hashes computed during this call. No persistent cache is used.
"""
import json
from pathlib import Path
from .provenance import digest,engine_inventory,file_hash


def verify_engine_manifest(path: Path, simulator_root: Path) -> dict:
    engine = json.loads(path.read_text(encoding='utf-8'))
    tree = engine['runtime_tree']
    if Path(tree['root']).resolve() != simulator_root.resolve():
        raise ValueError('P0 engine manifest belongs to a different simulator root')
    if digest(tree['files']) != tree['tree_sha256']:
        raise ValueError('P0 engine tree manifest is corrupt')
    if engine['pin_discrepancies'] or engine['rebuild']['mismatches']:
        raise ValueError('P0 engine gate did not pass')
    # The shared inventory discovers all scopes and loaded packages, resolves
    # paths inside root and hashes every current file. Run it on every call.
    current = engine_inventory(simulator_root, engine.get('loaded_modules', []))
    recorded_paths = {r['path'] for r in tree['files']}
    current_by_path = {r['path']: r for r in current['files']}
    current_paths = set(current_by_path)
    if len(recorded_paths) != len(tree['files']):
        raise ValueError('P0 engine tree contains duplicate paths')
    if recorded_paths != current_paths:
        raise ValueError(f'P0 engine inventory changed: added={sorted(current_paths-recorded_paths)}, removed={sorted(recorded_paths-current_paths)}')
    for row in tree['files']:
        if current_by_path[row['path']]['sha256'] != row['sha256']:
            raise ValueError(f"P0 engine content changed: {row['path']}")
    return {'manifest_path':str(path.resolve()),'manifest_sha256':file_hash(path),
            'tree_sha256':tree['tree_sha256'],'actual':engine['actual'],
            'verified_files':len(tree['files'])}
