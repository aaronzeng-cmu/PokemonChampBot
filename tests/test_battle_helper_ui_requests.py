"""Request coalescing and late-result rejection. No Qt."""

from __future__ import annotations

from src.battle_helper.contracts import BattleSnapshot
from src.battle_helper.ui.presentation import HelperPresentation
from src.battle_helper.ui.requests import AnalysisRequest, RequestGate


def _request(revision: int, generation: int, sequence: int, bundle: str = "") -> AnalysisRequest:
    snapshot = BattleSnapshot(battle_id="b1", session_id="s1", sequence=sequence, lifecycle_epoch=1)
    return AnalysisRequest(
        revision=revision,
        source_generation=generation,
        snapshot=snapshot,
        selected_bundle_id=bundle,
        source_kind="replay",
        source_name="replay:test.jsonl",
    )


def _result(request: AnalysisRequest) -> HelperPresentation:
    return HelperPresentation(
        request_revision=request.revision,
        source_generation=request.source_generation,
        battle_id=request.snapshot.battle_id if request.snapshot else "",
        session_id=request.snapshot.session_id if request.snapshot else "",
        lifecycle_epoch=request.snapshot.lifecycle_epoch if request.snapshot else 0,
        sequence=request.snapshot.sequence if request.snapshot else 0,
        fingerprint=request.snapshot.context_fingerprint() if request.snapshot else "",
        selected_bundle_id=request.selected_bundle_id,
    )


def test_board_identity_ignores_journal_sequence():
    from src.battle_helper.ui.requests import board_identity

    first = BattleSnapshot(battle_id="b1", session_id="s1", sequence=4, lifecycle_epoch=1)
    second = BattleSnapshot(battle_id="b1", session_id="s1", sequence=9000, lifecycle_epoch=1)
    assert board_identity(first) == board_identity(second)
    assert first.identity_key() != second.identity_key()


def test_one_inflight_and_one_pending_replaced():
    gate = RequestGate()
    first = _request(gate.next_revision(), gate.source_generation, 4)
    assert gate.submit(first) is first
    second = _request(gate.next_revision(), gate.source_generation, 9)
    assert gate.submit(second) is None
    third = _request(gate.next_revision(), gate.source_generation, 15)
    assert gate.submit(third) is None
    accepted, nxt = gate.finish(_result(first))
    assert accepted is False
    assert nxt is third
    accepted, nxt = gate.finish(_result(third))
    assert accepted is True
    assert nxt is None


def test_candidate_change_at_same_sequence_is_a_new_revision():
    gate = RequestGate()
    first = _request(gate.next_revision(), gate.source_generation, 73, bundle="ingame_0")
    gate.submit(first)
    second = _request(gate.next_revision(), gate.source_generation, 73, bundle="ingame_1")
    assert first.identity == second.identity
    assert first.revision != second.revision
    assert gate.submit(second) is None
    accepted, nxt = gate.finish(_result(first))
    assert accepted is False
    assert nxt is not None and nxt.selected_bundle_id == "ingame_1"


def test_source_generation_rejects_results_from_a_previous_file():
    gate = RequestGate()
    first = _request(gate.next_revision(), gate.source_generation, 73)
    gate.submit(first)
    gate.bump_source()
    second = _request(gate.next_revision(), gate.source_generation, 4)
    # Previous in-flight still occupies the slot until it finishes.
    assert gate.in_flight == first.revision
    gate.submit(second)
    accepted, nxt = gate.finish(_result(first))
    assert accepted is False
    assert nxt is second
    accepted, _ = gate.finish(_result(second))
    assert accepted is True


def test_battle_end_invalidates_inflight_and_drops_queued_analysis():
    gate = RequestGate()
    active = _request(gate.next_revision(), gate.source_generation, 73)
    gate.submit(active)
    pending = _request(gate.next_revision(), gate.source_generation, 74)
    gate.submit(pending)
    end_revision = gate.invalidate_pending()
    assert end_revision > pending.revision
    assert gate.pending is None
    accepted, next_request = gate.finish(_result(active))
    assert not accepted
    assert next_request is None
