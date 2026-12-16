import hashlib
import json
from contextlib import closing
from datetime import date
from pathlib import Path
import sqlite3

import pytest

from deploy.exhibition.backup_sqlite import backup
from deploy.exhibition.stage import allowed, write_stage


@pytest.mark.parametrize("name", [
    ".env", "web/exhibition/.env.local", "vendor/engine/.git/config", "config/__pycache__/settings.pyc",
    "vendor/engine/logs/latest", "web/tmp/session", "src/model.pt", "config/previous.pth",
    "data/backup.BAK", "vendor/engine/nested.db", "data/exhibition/exhibition.sqlite",
])
def test_excludes_runtime_state_and_other_models(name):
    assert not allowed(Path(name))


@pytest.mark.parametrize("name", [
    "deploy/exhibition/env.example", "vendor/showdown-engine/node_modules/.package-lock.json",
    "vendor/showdown-engine/node_modules/pokemon-showdown/dist/sim/index.js",
    "web/exhibition/css/app.css", "src/doubles/selfplay/__init__.py",
])
def test_allows_runtime_files(name):
    assert allowed(Path(name))


def test_manifest_hashes_describe_exact_staged_bytes(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    outputs = {Path("model/final.pt"): b"model\x00", Path("scripts/bridge.js"): b"bridge\r\n"}
    sources = {}
    for rel, data in outputs.items():
        source = inputs / rel.name
        source.write_bytes(data)
        sources[rel] = source
    (inputs / ".env").write_text("excluded")
    out = tmp_path / "image"
    write_stage(out, sources, "a" * 40)
    manifest = json.loads((out / "STAGED.json").read_bytes())
    assert manifest == {
        "git_commit": "a" * 40, "total_bytes": sum(map(len, outputs.values())), "file_count": 2,
        "files": {p.as_posix(): hashlib.sha256(data).hexdigest() for p, data in outputs.items()},
    }
    assert {p.relative_to(out) for p in out.rglob("*") if p.is_file()} == {*outputs, Path("STAGED.json")}
    assert all((out / rel).read_bytes() == data for rel, data in outputs.items())


def test_live_wal_snapshot_and_daily_rotation(tmp_path):
    db = tmp_path / "live.sqlite"
    dest = tmp_path / "backups"
    dest.mkdir()
    for filename in ("exhibition-2001-02-03.sqlite", "exhibition-2001-02-04.sqlite", "unrelated.sqlite"):
        (dest / filename).touch()
    with closing(sqlite3.connect(db)) as live:
        live.execute("PRAGMA journal_mode=WAL")
        live.execute("CREATE TABLE events (id INTEGER)")
        for n in (1, 2):
            live.execute("INSERT INTO events VALUES (?)", (n,))
            live.commit()
            target = backup(db, dest, keep=2)
            with closing(sqlite3.connect(target)) as snap:
                assert snap.execute("SELECT COUNT(*) FROM events").fetchone() == (n,)
    assert target.name == f"exhibition-{date.today()}.sqlite"
    assert {p.name for p in dest.iterdir()} == {target.name, "exhibition-2001-02-04.sqlite", "unrelated.sqlite"}


def test_backup_refuses_missing_source_and_invalid_retention(tmp_path):
    db = tmp_path / "missing.sqlite"
    with pytest.raises(FileNotFoundError):
        backup(db, tmp_path)
    with pytest.raises(ValueError):
        backup(db, tmp_path, keep=0)
    assert not db.exists()


def test_invalid_identity_fails_before_touching_an_existing_bundle(tmp_path):
    import importlib.util
    from pathlib import Path as _P
    spec = importlib.util.spec_from_file_location('stage_mod', _P(__file__).resolve().parents[2] / 'deploy/exhibition/stage.py')
    stage_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stage_mod)
    out = tmp_path / 'bundle'
    out.mkdir()
    (out / 'STAGED.json').write_text('{}')
    (out / '.env').write_text('SECRET=1')
    custom = tmp_path / 'custom.pt'
    custom.write_bytes(b'not a real checkpoint')
    with pytest.raises(ValueError, match='model-version'):
        stage_mod.stage(out, custom)
    assert (out / '.env').read_text() == 'SECRET=1' and (out / 'STAGED.json').is_file()
