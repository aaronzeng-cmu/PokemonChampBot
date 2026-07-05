"""Deployment session logging."""

from __future__ import annotations

from pathlib import Path

from src.cv_bridge.deploy_session import DeploySession


def test_deploy_session_battle_lifecycle(tmp_path: Path):
    sess = DeploySession.create(
        tmp_path,
        battle_format="doubles",
        live=True,
        team_path="teams/foo.json",
        max_battles=2,
    )
    battle_dir = sess.begin_battle()
    assert battle_dir.name == "battle_001"
    sess.record_issue("unparsed_log", "hello", state="ANIMATION")
    sess.finalize_battle(meta={"decisions": 3}, issues=[{"category": "unparsed_log"}])
    assert sess.battles_completed == 1
    assert sess.should_continue_after_battle()
    battle_dir2 = sess.begin_battle()
    assert battle_dir2.name == "battle_002"
    sess.finalize_battle(meta={"decisions": 1})
    assert sess.battles_completed == 2
    assert not sess.should_continue_after_battle()
    assert (sess.session_dir / "session_summary.json").is_file()
    assert (battle_dir / "issues.jsonl").is_file()
