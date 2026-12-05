"""Bounded evaluation storage with the original flat game/receipt format.

Only compact receipts scale with the schedule. Callers load or collect at most
one chunk in a separate function scope, releasing it before starting the next.
The accepted pilot writer and auditor are unchanged.
"""
from pathlib import Path

from . import archival_contract as archive, rollout_storage as storage
from .batched_pilot import semantic_game
from .provenance import digest, write_json
from .restricted_capability import require

MAX_EVALUATION_CHUNK = 64


def chunk_size(design):
    # Archived designs predate this field; read-only audits use the same bound.
    n = design.get('evaluation_chunk_games', MAX_EVALUATION_CHUNK)
    require(type(n) is int and 1 <= n <= MAX_EVALUATION_CHUNK, 'Evaluation chunk must be1..64')
    return n


class GameWriter:
    def __init__(self, folder, rows, version):
        require(rows and len({r['id'] for r in rows}) == len(rows), 'Unique evaluation schedule required')
        self.folder, self.rows, self.version = Path(folder), rows, version
        self.records = []
        self.folder.mkdir()

    def append(self, rows, games):
        offset = len(self.records)
        require(0 < len(rows) == len(games) <= MAX_EVALUATION_CHUNK
                and rows == self.rows[offset:offset+len(rows)], 'Exact next bounded evaluation chunk required')
        for row, game in zip(rows, games, strict=True):
            require(game['complete'] is True and game['terminated'] is True and game['truncated'] is False,
                    'Incomplete evaluation game; preserve without replacement')
            path = self.folder / f'game-{row["id"]}.json.gz'
            receipt = storage.write(path, game)
            self.records.append({'id': row['id'], 'file': path.name, 'storage': receipt,
                'behavior_version': self.version, 'complete': game['complete'], 'boundaries': game['boundaries'],
                'actor_decisions': game['actor_decisions'], 'rewards': game['rewards'],
                'semantic_sha256': digest(semantic_game(game))})
            # A failure leaves a durable prefix, never a successful full index.
            write_json(self.folder / 'games.json', self.records)

    def finish(self):
        require(len(self.records) == len(self.rows), 'Incomplete evaluation index')
        return self.records


def checked_index(folder, rows):
    folder = Path(folder)
    records = archive.strict_json(folder / 'games.json')
    require(type(records) is list and len({r['id'] for r in rows}) == len(rows)
            and [r['id'] for r in records] == [r['id'] for r in rows],
            'Missing, duplicate, reordered or foreign scheduled game')
    expected = {f'game-{r["id"]}.json.gz' for r in rows} | {'games.json'}
    require({p.name for p in folder.iterdir()} == expected and all(p.is_file() for p in folder.iterdir()),
            'Stored game membership changed')
    require(all(r['file'] == f'game-{row["id"]}.json.gz' for r, row in zip(records, rows, strict=True)),
            'Game filename substitution')
    return records


def read_batch(folder, rows, records):
    require(0 < len(rows) == len(records) <= MAX_EVALUATION_CHUNK, 'Bounded exact evaluation batch required')
    games = []
    for row, record in zip(rows, records, strict=True):
        require(record['id'] == row['id'] and record['file'] == f'game-{row["id"]}.json.gz',
                'Game filename/schedule substitution')
        path = Path(folder) / record['file']
        require(path.stat().st_size == record['storage']['bytes'], 'Stored size differs')
        game = storage.read(path, record['storage']['sha256'])
        require(game['complete'] is True and game['terminated'] is True and game['truncated'] is False,
                'Partial or censored game cannot pass')
        require(record['complete'] is True
                and all(record[k] == game[k] for k in ('boundaries', 'actor_decisions', 'rewards'))
                and digest(semantic_game(game)) == record['semantic_sha256'],
                'Game receipt differs from stored values')
        games.append(game)
    return games
