import copy

from src.cv_bridge.board_reconciliation import BoardReconciler
from src.cv_bridge.state_tracker import LiveBattleTracker
from src.core.data.perspective import MonPerspective


def seed():
    tracker = LiveBattleTracker()
    tracker.enemy_species = ["oranguru", "sinistcha", "charizard"]
    tracker.state.team_roster["p2"] = list(tracker.enemy_species)
    for slot, species in (("p1a", "gyarados"), ("p2a", "oranguru")):
        tracker.state.mons[slot] = MonPerspective(slot=slot, species=species, hp=100, max_hp=100, active=True)
        tracker.state.active[slot] = species
        tracker._authoritative_active[slot] = species
    return tracker


def board(species="sinistcha", confidence=0.98):
    return {"player_slot_a": {"species_id": "gyarados", "hp": 100, "max_hp": 100, "hp_bar_present": True},
            "opp_slot_a": {"species_id": species, "hp": None, "max_hp": None, "hp_percent": 60, "hp_bar_present": True,
                           "species_confidence": confidence, "hp_confidence": 0.95}}


def test_missed_withdrawal_and_sendout_recover_after_distinct_frames():
    tracker, reconciler = seed(), BoardReconciler()
    initial = copy.deepcopy(tracker.state.mons["p2a"])
    for frame_id in (1, 1):
        accepted, result = reconciler.reconcile(tracker, board(), frame_id=frame_id, observed_at_s=1)
        assert result["status"] == "awaiting"
        assert "opp_slot_a" not in accepted
        assert tracker.state.mons["p2a"].species == initial.species
        assert tracker.state.mons["p2a"].hp == initial.hp
    accepted, result = reconciler.reconcile(tracker, board(), frame_id=2, observed_at_s=2)
    assert result["status"] == "ready"
    correction = result["corrections"][0]
    tracker.confirm_reconciled_identity(correction["slot"], correction["species"])
    tracker.update_turn(accepted)
    assert tracker.state.mons["p2a"].species == "sinistcha"
    assert tracker.state.mons["p2a"].hp == 60


def test_weak_unknown_duplicate_and_fainted_candidates_never_replace():
    for species, confidence in (("sinistcha", 0.4), ("pikachu", 0.99)):
        tracker, reconciler = seed(), BoardReconciler()
        for index in range(1, 5):
            _, result = reconciler.reconcile(tracker, board(species, confidence), frame_id=index, observed_at_s=index)
            assert result["status"] != "ready"
    tracker, reconciler = seed(), BoardReconciler()
    duplicate = board()
    duplicate["opp_slot_b"] = copy.deepcopy(duplicate["opp_slot_a"])
    _, result = reconciler.reconcile(tracker, duplicate, frame_id=1, observed_at_s=1)
    assert all(p["reason"] == "duplicate_identity" for p in result["pending"])
    tracker._mon_memory["p2:sinistcha"] = MonPerspective(slot="p2b", species="sinistcha", fainted=True)
    for index in (1, 2, 3):
        _, result = reconciler.reconcile(tracker, board(), frame_id=index, observed_at_s=index)
        assert not result["corrections"]


def test_empty_hud_needs_independent_confirmation_and_preserves_sash():
    tracker, reconciler = seed(), BoardReconciler()
    data = board("oranguru")
    data["opp_slot_a"] = {"hp_bar_present": False}
    accepted, first = reconciler.reconcile(tracker, data, frame_id=1, observed_at_s=1)
    assert first["status"] == "awaiting"
    accepted, second = reconciler.reconcile(tracker, data, frame_id=2, observed_at_s=2)
    assert second["status"] == "ready"
    tracker.update_turn(accepted)
    assert not tracker.state.mons["p2a"].active
    tracker = seed()
    tracker.state.mons["p2a"].focus_sash_survived = True
    for index in (3, 4, 5):
        _, result = reconciler.reconcile(tracker, data, frame_id=index, observed_at_s=index)
        assert result["status"] != "ready"


def test_deadline_and_history_gap_are_explicit_and_new_battle_resets():
    tracker, reconciler = seed(), BoardReconciler()
    reconciler.reconcile(tracker, board(), frame_id=1, observed_at_s=1)
    _, result = reconciler.reconcile(tracker, board(), frame_id=2, observed_at_s=10)
    assert result["status"] == "unresolved"
    assert not result["corrections"]
    reconciler.note_gap()
    _, result = reconciler.reconcile(tracker, board("oranguru"), frame_id=3, observed_at_s=11)
    assert result["status"] == "unresolved"
    assert result["history_complete"] is False
    reconciler.reset()
    _, result = reconciler.reconcile(tracker, board("oranguru"), frame_id=4, observed_at_s=12)
    assert result["status"] == "ready"


def test_invalid_hp_and_expired_empty_evidence_are_not_accepted():
    tracker, reconciler = seed(), BoardReconciler()
    for hp in (float("nan"), float("inf"), -1, 110, "unreadable"):
        data = board("oranguru")
        data["opp_slot_a"]["hp_percent"] = hp
        accepted, result = reconciler.reconcile(tracker, data, frame_id=1, observed_at_s=1)
        assert "opp_slot_a" not in accepted
        assert result["pending"][0]["reason"] == "invalid_hp"
    data["opp_slot_a"] = {"hp_bar_present": False}
    reconciler.reconcile(tracker, data, frame_id=2, observed_at_s=2)
    _, result = reconciler.reconcile(tracker, data, frame_id=3, observed_at_s=10)
    assert result["status"] == "unresolved"
    assert tracker.state.mons["p2a"].active
