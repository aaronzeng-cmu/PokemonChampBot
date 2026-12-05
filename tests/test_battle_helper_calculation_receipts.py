"""Pinned inputs, accepted deliveries, and local recording failure boundaries."""
from dataclasses import FrozenInstanceError, replace
import json
import os
from pathlib import Path
import threading
from uuid import uuid4

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from src.battle_helper.calculation_receipts import (
    CalculationInputs, CalculationReceipt, canonical, make_receipt, replay_receipt,
)
from src.battle_helper.contracts import BattleSnapshot
from src.battle_helper.receipt_store import ReceiptRecorder


def small_receipt(key="a"):
    inputs = CalculationInputs((), canonical({"value": key}), key, False)
    return make_receipt(inputs, BattleSnapshot(battle_id="battle", session_id="session"),
        revision=1, source_generation=1, source_kind="live", mega_choices={}, switch_choices={}).delivered()


@pytest.fixture(scope="module")
def real_calculation():
    from src.battle_helper.dex import get_dex
    from src.battle_helper.spec import load_spec, snapshot_from_spec
    from src.battle_helper.ui.requests import AnalysisRequest
    from src.battle_helper.ui.worker import AnalysisWorker
    built = snapshot_from_spec(load_spec("tests/fixtures/battle_helper/board_recorded_snow_ninetales.json"), get_dex())
    worker = AnalysisWorker()
    worker.initialize()
    assert worker._service is not None  # Missing local engines are failures here.
    request = AnalysisRequest(revision=1, source_generation=1, snapshot=built.snapshot,
        observed_snapshot=built.snapshot, own_sets=built.own_sets, source_kind="recorded")
    view = worker._analyze(request)
    assert not view.engine_error and view.receipt
    yield worker, request, view
    worker.shutdown()


def test_export_recomputes_selected_rolls_and_envelopes_without_metadata(real_calculation, monkeypatch):
    from src.battle_helper import dex
    from src.battle_helper.providers import champions_battle_data, pikalytics
    worker, _, view = real_calculation
    document = json.loads(view.receipt.delivered().export_bytes())
    assert document["reproducibility"] == "pinned_inputs"
    def unavailable(*args, **kwargs):
        raise AssertionError("Replay must not read current metadata or dex")
    monkeypatch.setattr(dex, "get_dex", unavailable)
    monkeypatch.setattr(champions_battle_data, "load_champions_battle_data", unavailable)
    monkeypatch.setattr(pikalytics, "load_pikalytics", unavailable)
    rebuilt = replay_receipt(document, worker._service.engine)
    expected = (*document["calculation"]["outgoing"], *(t["result"] for t in document["calculation"]["incoming"]))
    assert len(rebuilt["results"]) == len(expected) > 0
    for actual, old in zip(rebuilt["results"], expected):
        assert actual["envelope_percent"] == pytest.approx(old["envelope_percent"]) if old["envelope_percent"] else actual["envelope_percent"] is None
        for current, stored in zip(actual["candidates"], old["candidates"]):
            assert current["distribution"] == stored["distribution"]
            assert current["crit_distribution"] == stored["crit_distribution"]
            assert current["target_hp"] == stored["target_hp"]
        if old["selected"]:
            assert actual["selected"]["candidate_id"] == old["selected"]["candidate_id"]
            assert actual["selected"]["distribution"] == old["selected"]["distribution"]
    assert document["calculation"]["providers"]["meta_sha256"]
    assert document["calculation"]["engine"]["content_sha256"]


def test_explanations_and_copy_work_for_outgoing_and_incoming_without_requests(real_calculation):
    from src.battle_helper.ui.presentation import detail_for_cell
    worker, _, view = real_calculation
    requests = worker._service.engine.health().requests
    outgoing = next(cell for rows in view.damage_by_attacker.values() for row in rows for cell in row.cells if cell.has_numeric_damage)
    incoming = next(row for group in view.threats_by_defender.values() for row in (*group.revealed, *group.possible))
    for identity in (outgoing.view_id, incoming.view_id):
        detail = detail_for_cell(view, identity)
        assert detail
        text = "\n".join(detail.body_lines)
        for expected in ("Calculation inputs", "Why this number?", "Resolved stats:", "Engine field:", "modifier trace is unavailable", view.receipt.receipt_id):
            assert expected in text
            assert expected in detail.copy_text
    assert worker._service.engine.health().requests == requests


def test_multihit_mechanical_note_is_pinned_and_explicit_in_details(real_calculation):
    import copy
    from src.battle_helper.ui.presentation import detail_for_cell
    worker, request, _ = real_calculation
    own_sets = copy.deepcopy(request.own_sets)
    for profile in own_sets.values():
        profile["moves"] = ["Bullet Seed"]
    view = worker._analyze(replace(request, own_sets=own_sets))
    assert view.receipt and not view.engine_error
    document = view.receipt.document()
    result = next(result for result in document["calculation"]["outgoing"] if result["move_id"] == "bulletseed")
    raw = json.loads(result["selected"]["calculation"]["response_json"])
    assert "multihit_single_hit_rolls" in raw["mechanic_notes"]
    identity = next(cell.view_id for rows in view.damage_by_attacker.values() for row in rows for cell in row.cells if cell.move_id == "bulletseed")
    assert "total move damage is not modeled" in detail_for_cell(view, identity).copy_text


def test_receipt_projection_excludes_private_fields_and_immutably_pins_values(real_calculation):
    from src.battle_helper.calculation_receipts import context_facts, snapshot_data
    worker, request, view = real_calculation
    original = view.receipt.export_bytes()
    with pytest.raises(FrozenInstanceError):
        view.receipt.receipt_id = "changed"
    mon = next(iter(request.snapshot.mons.values()))
    private_mon = replace(mon, display_name="PRIVATE-NICKNAME", notes=("PRIVATE-DUMP",),
        native_identity_candidate={"username": "PRIVATE-USERNAME"})
    board = replace(request.snapshot, mons={mon.entity_id: private_mon},
        session_id="C:/Users/PRIVATE-USER/session", battle_id="PRIVATE-TRAINER", notes=("PRIVATE-JOURNAL",))
    projected = canonical(snapshot_data(board))
    facts = context_facts(board, {mon.entity_id: {"nickname": "PRIVATE-NICKNAME", "path": "C:/PRIVATE-PATH"}}, {})
    for forbidden in ("PRIVATE-NICKNAME", "PRIVATE-DUMP", "PRIVATE-USERNAME", "PRIVATE-USER", "PRIVATE-TRAINER", "PRIVATE-JOURNAL", "PRIVATE-PATH"):
        assert forbidden not in projected + facts
    document = json.loads(original)
    assert "showdown_dir" not in document["calculation"]["engine"]
    assert "raw_text" not in original.decode()
    mutated = document["contexts"][0]["engine_payload"]
    mutated["format_id"] = "changed"
    assert view.receipt.export_bytes() == original


def test_incomplete_and_incompatible_receipts_are_not_silently_replayed(real_calculation):
    worker, _, view = real_calculation
    doc = view.receipt.document()
    doc["schema_version"] += 1
    with pytest.raises(ValueError, match="schema"):
        replay_receipt(doc, worker._service.engine)
    doc = view.receipt.document()
    doc["calculation"]["engine"]["content_sha256"] = "different build"
    with pytest.raises(ValueError, match="incompatible"):
        replay_receipt(doc, worker._service.engine)
    with pytest.raises(ValueError, match="incomplete"):
        replay_receipt(small_receipt().document(), worker._service.engine)


def test_same_damage_different_item_assumptions_get_distinct_content_keys(real_calculation):
    from src.battle_helper.contracts import CandidateBundle, SetCandidate, Provenance
    from src.battle_helper.stats import champions_points_spread
    worker, request, _ = real_calculation
    service = worker._service
    target = request.snapshot.actives_for("them")[0]
    calculations = []
    for item in ("Leftovers", "Sitrus Berry"):
        candidate = SetCandidate("fixed", target.species.value,
            spread=champions_points_spread({"hp": 32, "spa": 32}, nature="Modest"),
            item=item, ability="Competitive", moves=("Ice Beam",))
        bundle = CandidateBundle("fixed", "fixed", Provenance.META_ASSUMPTION,
                                 assignment={target.entity_id: candidate})
        calculations.append(service.analyze(request.snapshot, own_sets=request.own_sets, bundles=(bundle,)))
    assert [r.selected.distribution for r in calculations[0].outgoing] == [r.selected.distribution for r in calculations[1].outgoing]
    assert calculations[0].calculation_inputs.fingerprint != calculations[1].calculation_inputs.fingerprint


def test_sequence_and_delivery_time_do_not_change_calculation_content(real_calculation):
    worker, request, view = real_calculation
    repeated = worker._analyze(replace(request, revision=request.revision + 1,
        snapshot=replace(request.snapshot, sequence=request.snapshot.sequence + 100)))
    assert repeated.receipt.content_key == view.receipt.content_key
    assert repeated.receipt.receipt_id != view.receipt.receipt_id


def test_real_receipt_fits_default_queue_and_disk_policy(real_calculation, tmp_path):
    _, _, view = real_calculation
    recorder = ReceiptRecorder(tmp_path)
    assert recorder.offer(view.receipt.delivered(), source_kind="live")
    recorder.close(timeout=3)
    assert recorder.status().written == 1 and recorder.status().failed == 0
    assert sum(p.stat().st_size for p in (tmp_path / "calculation_receipts").iterdir()) <= 10 * 1024**2


def test_provider_revision_pins_content_instead_of_mutable_file_path(tmp_path):
    from src.battle_helper.providers.champions_battle_data import ChampionsBattleDataProvider
    from src.battle_helper.providers.pikalytics import MetaProvider
    for provider in (ChampionsBattleDataProvider, MetaProvider):
        a, b = provider({"species": {}}, path=tmp_path / "same.json"), provider({"species": {}, "fetched_at": "changed"}, path=tmp_path / "same.json")
        assert a.content_sha256 != b.content_sha256
        assert a.content_sha256 == provider({"species": {}}).content_sha256


def test_switch_and_mega_receipt_keeps_original_observation(real_calculation):
    from test_battle_helper_switch_preview import replacement_board
    from src.battle_helper.mega_scenarios import available_mega_choices
    from src.battle_helper.switch_preview import apply_switch_choices
    from src.battle_helper.ui.requests import AnalysisRequest
    worker, _, _ = real_calculation
    dex, built = replacement_board()
    original = built.snapshot
    preview = apply_switch_choices(original, {"A": "us:1"})
    options = available_mega_choices(preview, dex, built.own_sets)
    mega = {entity: entries[-1].choice_id for entity, entries in options.items() if entity.startswith("them:")}
    result = worker._analyze(AnalysisRequest(50, 1, preview, own_sets=built.own_sets,
        observed_snapshot=original, source_kind="recorded", switch_selected={"A": "us:1"}, mega_choices=mega))
    assert result.receipt and not result.engine_error
    doc = result.receipt.document()
    observed, effective = doc["observed_input"], doc["calculation"]["effective_input"]
    assert observed["mons"]["us:1"]["slot"] is None
    assert effective["mons"]["us:1"]["slot"] == "A"
    assert original.mons["us:1"].slot is None
    assert doc["delivery"]["source_fingerprint"] == original.context_fingerprint()
    assert doc["delivery"]["effective_snapshot_fingerprint"] == result.analysis.input_fingerprint
    assert doc["delivery"]["scenario_overrides"]["switch"] == {"A": "us:1"}


def test_recording_default_only_accepts_delivered_live_calculations(tmp_path):
    recorder = ReceiptRecorder(tmp_path)
    receipt = small_receipt()
    for kind in ("recorded", "replay", "manual", "none"):
        assert not recorder.offer(receipt, source_kind=kind)
    assert not recorder.offer(replace(receipt, delivered_at_utc=""), source_kind="live")
    assert not tmp_path.exists() or not list(tmp_path.iterdir())
    assert recorder.offer(receipt, source_kind="live")
    recorder.close(timeout=3)
    files = list((tmp_path / "calculation_receipts").glob("*.json"))
    assert len(files) == 1
    assert json.loads(files[0].read_bytes())["event"] == "presentation_delivered"


def test_write_failure_does_not_kill_writer_or_raise_to_caller(tmp_path, monkeypatch):
    recorder = ReceiptRecorder(tmp_path)
    original = recorder._atomic_write
    calls = []
    def fail_once(*args):
        calls.append(threading.current_thread().name)
        if len(calls) == 1:
            raise OSError("disk unavailable")
        return original(*args)
    monkeypatch.setattr(recorder, "_atomic_write", fail_once)
    assert recorder.offer(small_receipt("a"), source_kind="live")
    assert recorder.offer(small_receipt("b"), source_kind="live")
    recorder.close(timeout=3)
    assert recorder.status().failed == 1
    assert recorder.status().written == 1
    assert all(name == "calculation-receipts" for name in calls)


def test_queue_count_and_bytes_remain_bounded(tmp_path, monkeypatch):
    recorder = ReceiptRecorder(tmp_path, queue_limit=1)
    entered, release = threading.Event(), threading.Event()
    def blocked(receipt):
        entered.set()
        assert release.wait(3)
    monkeypatch.setattr(recorder, "_record", blocked)
    try:
        assert recorder.offer(small_receipt("a"), source_kind="live")
        assert entered.wait(3)
        assert recorder.offer(small_receipt("b"), source_kind="live")
        assert not recorder.offer(small_receipt("c"), source_kind="live")
        assert recorder.status().queued == 2  # One active and one waiting.
        assert recorder.status().dropped == 1
    finally:
        release.set()
        recorder.close(timeout=3)
    too_small = ReceiptRecorder(tmp_path / "small", queue_bytes=1)
    assert not too_small.offer(small_receipt(), source_kind="live")
    assert too_small.status().dropped == 1
    assert not (tmp_path / "small").exists()
    too_small.close()


def test_retention_enforces_exact_bytes_age_and_atomic_cleanup(tmp_path):
    directory = tmp_path / "calculation_receipts"
    directory.mkdir()
    receipt = small_receipt()
    limit = len(receipt.export_bytes()) * 2
    expired = directory / "expired.json"
    expired.write_text("{}")
    os.utime(expired, (1, 1))
    interrupted = directory / ".receipt-crashed.part"
    interrupted.write_text("partial")
    recorder = ReceiptRecorder(tmp_path, max_bytes=limit)
    for _ in range(5):
        recorder._record(replace(receipt, receipt_id=uuid4().hex))
    files = list(directory.iterdir())
    assert sum(path.stat().st_size for path in files) <= limit
    assert len(files) == 2
    assert not expired.exists() and not interrupted.exists()
    assert all(json.loads(path.read_bytes())["receipt_id"] for path in files)
    recorder.close()


def test_atomic_export_failure_keeps_existing_file_and_removes_partial(tmp_path, monkeypatch):
    destination = tmp_path / "existing.json"
    destination.write_text("original")
    def fail(*args):
        raise OSError("atomic replace failed")
    monkeypatch.setattr(os, "replace", fail)
    recorder = ReceiptRecorder(tmp_path)
    assert recorder.export(small_receipt(), destination)
    recorder.close(timeout=3)
    assert destination.read_text() == "original"
    assert not list(tmp_path.glob("*.part"))
    assert recorder.status().failed == 1


def test_owned_export_failure_preserves_previous_receipt_during_rotation(tmp_path, monkeypatch):
    receipt = small_receipt()
    recorder = ReceiptRecorder(tmp_path, max_bytes=len(receipt.export_bytes()) * 2)
    recorder._record(receipt)
    destination = tmp_path / "calculation_receipts" / f"{receipt.receipt_id}.json"
    previous = destination.read_bytes()
    def fail(*args):
        raise OSError("replace failed")
    monkeypatch.setattr(os, "replace", fail)
    assert recorder.export(receipt, destination)
    recorder.close(timeout=3)
    assert destination.read_bytes() == previous
    assert not list(destination.parent.glob("*.part"))
    assert recorder.status().failed == 1


def test_oversized_receipts_never_write_partial_documents(tmp_path):
    recorder = ReceiptRecorder(tmp_path, max_bytes=1)
    assert recorder.offer(small_receipt(), source_kind="live")
    recorder.close(timeout=3)
    assert recorder.status().failed == 1 and recorder.status().written == 0
    assert not list(tmp_path.rglob("*.json"))


def test_disabled_recording_and_preference_failure_keep_explicit_export(tmp_path, monkeypatch):
    recorder = ReceiptRecorder(tmp_path, enabled=False)
    assert not recorder.offer(small_receipt(), source_kind="live")
    def fail(enabled):
        raise OSError("readonly preferences")
    monkeypatch.setattr(recorder, "_save_preference", fail)
    recorder.set_enabled(False)
    destination = tmp_path / "explicit.json"
    assert recorder.export(small_receipt(), destination)
    recorder.close(timeout=3)
    assert recorder.status().preference_failed
    assert recorder.status().exported == 1
    assert destination.is_file()


def test_automatic_upload_scanner_does_not_include_receipts(tmp_path):
    from src.battle_helper.auto_upload import AutoUploader
    directory = tmp_path / "calculation_receipts"
    directory.mkdir()
    (directory / "receipt.json").write_bytes(small_receipt().export_bytes())
    class Hosted:
        server = "https://example.invalid"
        home = tmp_path
        def auto_enabled_at(self):
            return 0
        def upload_allowed(self):
            return True
        def upload_session(self, folder):
            raise AssertionError("Receipts must never be uploaded")
    assert AutoUploader(Hosted(), tmp_path)._eligible(directory, 0) is False
    assert AutoUploader(Hosted(), tmp_path).scan_once().uploaded == 0


@pytest.fixture
def controller(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication
    from src.battle_helper.ui.controller import HelperController
    import config.helper_paths as paths
    monkeypatch.setattr(paths, "user_root", lambda: tmp_path)
    app = QApplication.instance() or QApplication([])
    controller = HelperController(start_worker=False, metadata_offline=True)
    yield controller
    controller.close()


def deliver(controller, view, receipt, *, accepted=True):
    from src.battle_helper.ui.requests import AnalysisRequest
    revision = controller.gate.next_revision()
    request = AnalysisRequest(revision=revision, source_generation=controller.gate.source_generation, snapshot=None)
    controller.gate.submit(request)
    delivery = json.loads(receipt.delivery_json)
    delivery.update(source_generation=controller.gate.source_generation, request_revision=revision)
    result = replace(view, receipt=replace(receipt, delivered_at_utc="", delivery_json=canonical(delivery)), request_revision=revision,
                     source_generation=controller.gate.source_generation, source_kind="live")
    if not accepted:
        controller.gate.next_revision()
    controller._on_worker_finished(result)


def test_controller_records_only_accepted_unfrozen_results(controller, real_calculation, monkeypatch):
    _, _, view = real_calculation
    offered = []
    monkeypatch.setattr(controller.receipt_recorder, "offer", lambda receipt, **kwargs: offered.append(receipt))
    deliver(controller, view, view.receipt, accepted=False)
    assert not offered
    controller.frozen = True
    deliver(controller, view, view.receipt)
    assert not offered
    controller.frozen = False
    deliver(controller, view, view.receipt)
    assert len(offered) == 1
    assert controller.presentation.receipt.delivered_at_utc
    assert offered[0] == controller.presentation.receipt


def test_consecutive_duplicate_suppression_preserves_a_b_a_and_source_changes(controller, real_calculation, monkeypatch):
    _, _, view = real_calculation
    offered = []
    monkeypatch.setattr(controller.receipt_recorder, "offer", lambda receipt, **kwargs: offered.append(receipt))
    a = view.receipt
    b = replace(a, receipt_id=uuid4().hex, calculation=replace(a.calculation, fingerprint="different-assumptions"))
    deliver(controller, view, a)
    first = controller.presentation.receipt
    deliver(controller, view, a)
    assert controller.presentation.receipt == first
    assert len(offered) == 1
    deliver(controller, view, b)
    deliver(controller, view, replace(a, receipt_id=uuid4().hex))
    assert len(offered) == 3
    controller.gate.bump_source()
    controller._swap(replace(view, receipt=None, analysis=None, source_generation=controller.gate.source_generation))
    deliver(controller, view, a)
    assert len(offered) == 4


def test_retained_updating_and_header_changes_keep_original_receipt(controller, real_calculation, monkeypatch):
    from src.battle_helper.ui.presentation import refresh_health
    _, request, view = real_calculation
    offered = []
    monkeypatch.setattr(controller.receipt_recorder, "offer", lambda receipt, **kwargs: offered.append(receipt))
    deliver(controller, view, view.receipt)
    original = controller.presentation
    next_board = replace(original, receipt=None, sequence=original.sequence + 100, analysis=None)
    retained = controller._keep_calculation_envelope(next_board, original)
    assert retained.receipt is original.receipt
    assert retained.analysis is original.analysis
    controller._swap(retained)
    controller._swap(refresh_health(retained, retained.source_health, snapshot=request.snapshot))
    assert controller.presentation.receipt is original.receipt
    assert len(offered) == 1


def test_old_source_result_and_recording_exception_do_not_interrupt_delivery(controller, real_calculation, monkeypatch):
    _, _, view = real_calculation
    from src.battle_helper.ui.requests import AnalysisRequest
    revision = controller.gate.next_revision()
    old_generation = controller.gate.source_generation
    controller.gate.submit(AnalysisRequest(revision, old_generation, None))
    controller.gate.bump_source()
    controller._on_worker_finished(replace(view, request_revision=revision, source_generation=old_generation))
    assert controller.presentation.receipt is None
    def fail(*args, **kwargs):
        raise OSError("unexpected recording failure")
    monkeypatch.setattr(controller.receipt_recorder, "offer", fail)
    deliver(controller, view, view.receipt)
    assert controller.presentation.receipt is not None
    assert controller.receipt_recorder.status().failed == 1


@pytest.mark.parametrize("boundary", ["service", "worker"])
def test_optional_capture_failure_preserves_valid_analysis(real_calculation, monkeypatch, boundary):
    from src.battle_helper import calculation_receipts, service
    from src.battle_helper.ui.presentation import detail_for_cell
    worker, request, original = real_calculation
    def fail(*args, **kwargs):
        raise OSError("capture unavailable")
    monkeypatch.setattr(service if boundary == "service" else calculation_receipts,
                        "build_inputs" if boundary == "service" else "make_receipt", fail)
    view = worker._analyze(request)
    assert not view.engine_error and not view.advice_blocked
    assert view.receipt is None
    identity = next(cell.view_id for rows in view.damage_by_attacker.values() for row in rows for cell in row.cells if cell.has_numeric_damage)
    assert "Calculation inputs unavailable" in detail_for_cell(view, identity).body_lines
    assert len(view.analysis.outgoing) == len(original.analysis.outgoing)


def test_recording_preference_persists_and_preserves_other_desktop_preferences(controller, tmp_path):
    from src.battle_helper.ui.controller import HelperController
    prefs = tmp_path / "desktop.json"
    prefs.write_text(json.dumps({"language": "en", "other_setting": 42}))
    controller.receipt_recorder.set_enabled(False)
    controller.receipt_recorder.close(timeout=3)
    assert json.loads(prefs.read_bytes()) == {"language": "en", "other_setting": 42, "record_calculation_receipts": False}
    reopened = HelperController(start_worker=False, metadata_offline=True)
    try:
        assert not reopened.receipt_recorder.status().enabled
    finally:
        reopened.close()


def test_new_receipt_refreshes_inspector_when_grid_values_are_unchanged(controller, real_calculation):
    from src.battle_helper.ui.main_window import CompanionWindow
    _, _, view = real_calculation
    window = CompanionWindow(controller)
    try:
        window.apply_presentation(view)
        identity = next(cell.view_id for rows in view.damage_by_attacker.values() for row in rows for cell in row.cells if cell.has_numeric_damage)
        window._inspect_cell(identity)
        updated = replace(view, receipt=replace(view.receipt, receipt_id=uuid4().hex))
        window.apply_presentation(updated)
        assert updated.receipt.receipt_id in window._detail_body.text()
        assert updated.receipt.receipt_id in window._current_copy
        assert view.receipt.receipt_id not in window._current_copy
    finally:
        window.close()


def test_threat_keyboard_inspection_copy_and_explicit_export(controller, real_calculation, tmp_path, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QPushButton
    from src.battle_helper.ui.main_window import CompanionWindow, QFileDialog
    worker, _, view = real_calculation
    window = CompanionWindow(controller)
    try:
        window.apply_presentation(view)
        window._tabs_widget.setCurrentIndex(1)
        window.show()
        window.activateWindow()
        QApplication.processEvents()
        requests = worker._service.engine.health().requests
        identity, (host, _, button) = next(iter(window._threat_row_widgets.items()))
        assert isinstance(button, QPushButton)
        button.setFocus()
        QApplication.processEvents()
        QTest.keyClick(button, Qt.Key_Return)
        assert not controller.frozen
        assert controller.inspected_cell_id == identity
        assert "Calculation inputs" in window._detail_body.text()
        window._copy_detail()
        assert view.receipt.receipt_id in QApplication.clipboard().text()
        destination = tmp_path / "explicit.json"
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(destination), "JSON"))
        window._export_receipt_btn.click()
        controller.receipt_recorder.close(timeout=3)
        assert destination.is_file()
        assert json.loads(destination.read_bytes())["receipt_id"] == view.receipt.receipt_id
        assert worker._service.engine.health().requests == requests
    finally:
        window.close()


def test_new_receipt_captions_and_placeholders_cover_all_languages(real_calculation, controller):
    from string import Formatter
    from PySide6.QtWidgets import QApplication
    from src.battle_helper.localization import LANGUAGES
    from src.battle_helper.ui.localization import catalog, install_localization, tr
    from src.battle_helper.ui.presentation import detail_for_cell
    _, _, view = real_calculation
    identity = next(cell.view_id for rows in view.damage_by_attacker.values() for row in rows for cell in row.cells if cell.has_numeric_damage)
    detail = detail_for_cell(view, identity)
    app = QApplication.instance()
    try:
        for language in LANGUAGES:
            if language == "en":
                continue
            install_localization(app, language)
            translations = catalog(language)
            assert translations["Calculation inputs"] in tr("\n".join(detail.body_lines))
            assert translations["Why this number?"] in tr("\n".join(detail.body_lines))
            assert translations["none reported"] in tr("\n".join(detail.body_lines))
            assert translations["Export calculation receipt…"] != "Export calculation receipt…"
            for source, translated in translations.items():
                placeholders = lambda text: {f for _, f, _, _ in Formatter().parse(text) if f is not None}
                assert placeholders(source) == placeholders(translated)
    finally:
        install_localization(app, "en")
