"""Resource observation tolerates atomic renames; integrity checks do not."""
from pathlib import Path
import pytest
from src.doubles.selfplay.diverse_host import storage_bytes


def test_current_regular_files_and_nested_outputs(tmp_path):
    (tmp_path/'a').write_bytes(b'ab');nested=tmp_path/'nested';nested.mkdir()
    (nested/'b').write_bytes(b'123')
    assert storage_bytes([tmp_path])==5
    assert storage_bytes([tmp_path/'missing'])==0


def test_atomic_progress_rename_during_enumeration(tmp_path,monkeypatch):
    target=tmp_path/'progress.partial.json';target.write_bytes(b'123')
    stable=tmp_path/'stable';stable.write_bytes(b'12345')
    original=Path.stat;seen=[]
    def stat(path,*args,**kwargs):
        if path==target:
            seen.append(path);target.unlink()
        return original(path,*args,**kwargs)
    monkeypatch.setattr(Path,'stat',stat)
    assert storage_bytes([tmp_path])==5 and len(seen)==1


def test_permission_failure_is_not_silently_skipped(tmp_path,monkeypatch):
    target=tmp_path/'data';target.write_bytes(b'x');original=Path.stat
    def stat(path,*args,**kwargs):
        if path==target:raise PermissionError('controlled denied file')
        return original(path,*args,**kwargs)
    monkeypatch.setattr(Path,'stat',stat)
    with pytest.raises(PermissionError):storage_bytes([tmp_path])


def test_nonregular_directories_do_not_count_as_artifact_bytes(tmp_path):
    (tmp_path/'empty').mkdir()
    assert storage_bytes([tmp_path])==0
