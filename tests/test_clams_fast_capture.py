import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.core.data.perspective import MonPerspective
from src.cv_bridge.board_reconciliation import BoardReconciler
from src.cv_bridge.shadow_loop import ShadowLoop
from src.cv_bridge.state_tracker import LiveBattleTracker


FIXTURE = json.loads((Path(__file__).parent / "fixtures/live_identity/clams_fast_delphox.json").read_text())


def test_accepted_sendout_expands_stale_preview_candidates_once():
    class Perception:
        enemy_team_species = list(FIXTURE["preview_enemy"])
        def set_enemy_team(self, species):
            self.enemy_team_species = species
    records = []
    loop = SimpleNamespace(perception=Perception(), _append_battle_log_record=records.append)
    event = {"type": "sent_out", "is_opponent": True, "species": FIXTURE["accepted_sendout"]}
    ShadowLoop._refresh_enemy_recognition_after_sendout(loop, event, applied=True)
    assert loop.perception.enemy_team_species == FIXTURE["preview_enemy"] + ["delphox"]
    assert records[0]["added"] == ["delphox"]
    ShadowLoop._refresh_enemy_recognition_after_sendout(loop, event, applied=True)
    assert len(records) == 1


@pytest.mark.parametrize("applied,opponent,kind", [(False, True, "sent_out"), (True, False, "sent_out"), (True, True, "move")])
def test_unapplied_or_non_opponent_sendout_cannot_expand_recognition(applied, opponent, kind):
    def unexpected(*args):
        pytest.fail("unexpected candidate mutation")
    loop = SimpleNamespace(perception=SimpleNamespace(set_enemy_team=unexpected, enemy_team_species=[]))
    event = {"type": kind, "is_opponent": opponent, "species": ["delphox"]}
    ShadowLoop._refresh_enemy_recognition_after_sendout(loop, event, applied=applied)


@pytest.mark.parametrize("sample", FIXTURE["rows"], ids=lambda r: str(r["frame_id"]))
def test_saved_pixels_after_candidate_expansion_preserve_reconciliation_gates(sample):
    tracker = LiveBattleTracker(battle_format="doubles")
    tracker.load_player_team_file("teams/champions_live_team.json")
    tracker.enemy_species = FIXTURE["preview_enemy"] + ["delphox"]
    for key, slot in dict(us_a="p1a", us_b="p1b", opp_a="p2a", opp_b="p2b").items():
        data = sample["actives"][key]
        tracker.state.mons[slot] = MonPerspective(slot=slot, **data)
        tracker.state.active[slot] = data["species"]
        tracker._authoritative_active[slot] = data["species"]
    raw = copy.deepcopy(sample["perception"])
    _, original = BoardReconciler().reconcile(tracker, raw, frame_id=sample["frame_id"], observed_at_s=10)
    assert original["status"] != "ready"
    raw[sample["slot_key"]].update(sample["expanded_evidence"])
    accepted, corrected = BoardReconciler().reconcile(tracker, raw, frame_id=sample["frame_id"], observed_at_s=10)
    if sample["frame_id"] in (780, 927):
        assert corrected["status"] == "ready"
        assert accepted["opp_slot_a"]["species_id"] == "delphox"
    else:
        # Expanding the pool is not permission to accept weak, wrong identities.
        assert corrected["status"] != "ready"
