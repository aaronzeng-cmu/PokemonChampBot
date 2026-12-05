"""Install and verify the pinned Pokemon Showdown simulator under vendor/showdown-engine/.

The exhibition server, OTS search bridge, team fetcher and M-D evaluation tools all run
battles on this checkout (path from data/<reg>/showdown_*_manifest.json). It is git-ignored;
`npm ci` rebuilds it from vendor/showdown-engine/package-lock.json, and the build is checked against
the pinned dist_sha256 in config/simulator/pokemon_showdown.json.

  python scripts/setup_showdown_engine.py            # install if missing, then verify
  python scripts/setup_showdown_engine.py --verify   # verify only
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / 'vendor/showdown-engine'
PIN = ROOT / 'config/simulator/pokemon_showdown.json'


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--verify', action='store_true', help='Only verify an existing install')
    ap.add_argument('--force', action='store_true', help='Reinstall even if the build is present')
    args = ap.parse_args()

    pin = json.loads(PIN.read_text(encoding='utf-8'))
    engine = ROOT / pin['checkout_relative_to_repo']
    index_js = engine / 'dist/sim/index.js'

    if not args.verify and (args.force or not index_js.is_file()):
        npm = shutil.which('npm')
        if npm is None:
            print('npm not found; install Node.js >= 22.18 first.', file=sys.stderr)
            return 2
        print(f'Installing pokemon-showdown@{pin["commit"][:7]} into {VENDOR} ...', flush=True)
        subprocess.run([npm, 'ci'], cwd=VENDOR, check=True)

    if not index_js.is_file():
        print(f'Missing build: {index_js}. Run without --verify to install.', file=sys.stderr)
        return 1
    actual = sha256(index_js)
    if actual != pin['dist_sha256']:
        print(f'dist/sim/index.js sha256 {actual} != pinned {pin["dist_sha256"]}', file=sys.stderr)
        return 1
    print(f'OK: Showdown {pin["package_version"]} @ {pin["commit"][:7]} ({pin["format_id"]}) at {engine}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
