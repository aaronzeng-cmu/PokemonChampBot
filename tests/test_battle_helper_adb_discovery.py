from src.battle_helper.adb_discovery import find_ldplayer_adb


def test_finds_ldplayer_on_another_drive(tmp_path):
    drive = tmp_path / "D"
    adb = drive / "LDPlayer" / "LDPlayer14" / "adb.exe"
    adb.parent.mkdir(parents=True)
    adb.write_bytes(b"")
    assert find_ldplayer_adb(roots=[tmp_path / "C", drive]) == adb


def test_explicit_existing_path_takes_priority(tmp_path):
    adb = tmp_path / "custom" / "adb.exe"
    adb.parent.mkdir()
    adb.write_bytes(b"")
    assert find_ldplayer_adb(adb, roots=[]) == adb
