"""Take a dated, online snapshot of the exhibition database."""
import argparse
from contextlib import closing
from datetime import date
import os
from pathlib import Path
import re
import sqlite3
import tempfile

# Host crontab (use the absolute path to the staged directory):
# 15 3 * * * cd /srv/exhibition && docker compose exec -T app python deploy/exhibition/backup_sqlite.py --db /data/exhibition.sqlite --dest /data/backups


def backup(db: Path, dest: Path, keep: int = 14) -> Path:
    if keep < 1:
        raise ValueError("--keep must be at least 1")
    db = db.resolve(strict=True)
    dest.mkdir(parents=True, exist_ok=True)
    target = dest / f"exhibition-{date.today().isoformat()}.sqlite"
    if target.resolve() == db:
        raise ValueError("The snapshot would overwrite the live database")
    with tempfile.NamedTemporaryFile(dir=dest, delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as source:
            with closing(sqlite3.connect(pending)) as snapshot:
                source.backup(snapshot, pages=256)
        os.replace(pending, target)
    finally:
        pending.unlink(missing_ok=True)

    copies = sorted(
        path for path in dest.iterdir()
        if re.fullmatch(r"exhibition-\d{4}-\d{2}-\d{2}\.sqlite", path.name)
        and path.is_file() and path.resolve() != db
    )
    for old in copies[:-keep]:
        old.unlink(missing_ok=True)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--keep", type=int, default=14)
    args = parser.parse_args()
    print(backup(args.db, args.dest, args.keep))
