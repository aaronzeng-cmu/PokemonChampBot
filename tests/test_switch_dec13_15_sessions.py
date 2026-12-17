"""Dec 13-15 live Step 5 sessions (logs/switch_live/20261213_223814, 20261214_215001, 20261215_200104).

Scored against blind video labels in tests/fixtures/switch_advisor/labeled_live_dec13_15.json with
scripts/score_switch_live_session.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.cv_bridge.switch_live_advisor import DEFAULT_DEX_PATH, load_own_team_from_export
from src.cv_bridge.switch_state_machine import SwitchBattleStateMachine

from test_switch_state_machine import _obs, _opp, _own

ROOT = Path(__file__).resolve().parents[1]
SINGLES_TEAM = ROOT / "teams" / "reg_md_singles_team.txt"
LABELS = ROOT / "tests" / "fixtures" / "switch_advisor" / "labeled_live_dec13_15.json"


@pytest.fixture(scope="module")
def dex():
    return json.loads(DEFAULT_DEX_PATH.read_text(encoding="utf-8"))


def _singles_battle(dex) -> SwitchBattleStateMachine:
    specs, _ = load_own_team_from_export(SINGLES_TEAM, DEFAULT_DEX_PATH)
    sm = SwitchBattleStateMachine(specs, dex)
    sm.set_battle_format("singles")
    enemy = ["kingambit", "empoleon", "sylveon", "garchomp", "charizard", "primarina"]
    for t in (1.0, 1.5, 2.0):
        sm.ingest(_obs(t, "TEAM_PREVIEW", tp_enemy=enemy))
    sm.update_teampreview_own_selections(3.0, ["primarina", "salamence", "archaludon"])
    sm.ingest(_obs(70.0, "ANIMATION", log_text="Go! Primarina!"))
    return sm


def _menu(sm, t):
    return sm.ingest(_obs(t, "TURN_DECISION", own_a=_own(0, "primarina", 187, 187), opp_b=_opp(1, "empoleon", 100.0)))


@pytest.mark.skipif(not SINGLES_TEAM.exists(), reason="Singles team export missing")
def test_move_info_footer_is_not_turn_evidence(dex):
    """Dec 13 23:06 B5 T1 (80.96-86.42 s): with Move Info open, one frame read as an animation and the panel
    footer "Terminology  B Close" as a log line. "close" is in Close Combat, so the turn advanced when the
    command menu came back and the same Sparkling Aria was published again as turn 2."""
    sm = _singles_battle(dex)
    first = _menu(sm, 80.96)
    assert first.should_recommend and first.turn == 1
    sm.ingest(_obs(83.03, "ANIMATION", log_text="Terminology B Close", popups=[{"text": "Cures targets of their burns"}]))
    restored = sm.ingest(_obs(83.21, "MOVE_SELECTION"))
    assert restored.advice_status == "ready"
    sm.ingest(_obs(85.5, "ANIMATION"))
    again = _menu(sm, 86.42)
    assert again.turn == 1 and not again.should_recommend


@pytest.mark.skipif(not SINGLES_TEAM.exists(), reason="Singles team export missing")
def test_real_close_combat_message_is_still_turn_evidence(dex):
    sm = _singles_battle(dex)
    assert sm._is_turn_evidence_log("The opposing Golisopod used Close Combat!")
    assert sm._is_turn_evidence_log("Primarina used Sparkling Aria!")
    for panel in ("Terminology B Close", "B Close", "Category Power Accuracy", "Battle Info", "Move Info"):
        assert not sm._is_turn_evidence_log(panel), panel


@pytest.mark.skipif(
    not all((ROOT / "logs" / "switch_live" / s / "events.jsonl").exists()
            for s in ("20261213_223814", "20261214_215001", "20261215_200104")),
    reason="Dec 13-15 live journals not present",
)
def test_live_publications_score_against_blind_labels():
    from scripts.score_switch_live_session import score, summarize

    result = score(LABELS)
    summary = summarize(result)
    for fmt, labeled in (("singles", 110), ("doubles", 65)):
        assert summary[fmt]["labeled"] == summary[fmt]["covered"] == labeled
        assert summary[fmt]["content_errors"] == 0
        assert summary[fmt]["stale_measure"] == "upper_bound_from_screen_changes"
    assert summary["singles"]["reissued_same_command"] == 1  # the phantom turn, fixed after these sessions
    assert summary["doubles"]["reissued_same_command"] == 0
    assert summary["unmatched_publications"] == summary["cross_battle_clips"] == 0
    phantom = next(r for r in result["decisions"] if r["id"] == "c05_d01")
    assert phantom["advisor_turns"] == [1, 2]


def test_blind_labels_cover_both_formats():
    labels = json.loads(LABELS.read_text(encoding="utf-8"))
    decisions = [(c["format"], d) for s in labels["sessions"] for c in s["clips"] for d in c["decisions"]]
    assert len(decisions) == 175
    assert sum(1 for f, _ in decisions if f == "singles") == 110
    assert {d["phase"] for _, d in decisions} == {"TEAM_PREVIEW", "TURN_DECISION", "FORCE_SWITCH"}
    assert any(d.get("reason", "").startswith("pivot") for _, d in decisions)
    assert any(d.get("ally_a") == ["vacant"] for f, d in decisions if f == "doubles")
