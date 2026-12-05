"""Read-only exact-run progress; never hashes or promotes partial result trees."""
from pathlib import Path
import argparse
import hashlib
import json


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--proposal', required=True); p.add_argument('--sha256', required=True)
    a = p.parse_args(); path = Path(a.proposal); raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == a.sha256
    m = json.loads(raw); root = Path(m['canonical_output']); start = Path(m['launch_capture_folder']).parent
    def read(path):
        try: return json.loads(path.read_text(encoding='utf-8-sig'))
        except FileNotFoundError: return None
    commands = {label: read(folder/'command.json') for label, folder in [
        ('launcher', start/'long-cli'), ('outer', root.parent/(root.name+'.outer')),
        ('host', root.parent/(root.name+'.host')), ('finalization', start/'finalization-cli')]}
    print(json.dumps({'run_id': m['run_id'], 'claim_consumed': Path(m['claim']).exists(),
        'progress': read(root/'progress.json'), 'resources': read(root.parent/(root.name+'.host/progress.json')),
        'commands': commands, 'completion_result': read(start/'completion-result.json'),
        'partial_strength_claim': False}, indent=2))


if __name__ == '__main__': main()
