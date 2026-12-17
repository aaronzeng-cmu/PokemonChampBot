"""Roll inspection uses pinned distributions without recalculating a board."""
from dataclasses import replace
import copy
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from config.regulation import REGULATION
from src.battle_helper.contracts import Provenance
from src.battle_helper.results import CandidateDamage, Feasibility, KoAssessment, MoveDamageResult, RollDistribution
from src.battle_helper.stats import HpInterval, hp_interval_from_percent
from src.battle_helper.ui.damage_details import inspect_rolls
from src.battle_helper.ui.presentation import detail_for_cell


def result_with(*, normal=(20, 20, 21, 22), critical=(30, 30, 31, 32), hp=None):
    candidate = CandidateDamage("selected", "selected spread", Provenance.META_ASSUMPTION,
        RollDistribution(normal, 100), RollDistribution(critical, 100) if critical is not None else None,
        hp or HpInterval(21, 22, 100))
    return MoveDamageResult("us:0", "Milotic", "them:0", "Milotic", "icebeam", "Ice Beam",
                            selected=candidate, candidates=(candidate,))


def test_duplicate_rolls_and_bounded_ko_counts_keep_actual_roll_count():
    result = result_with()
    normal = inspect_rolls(result)
    text = "\n".join(normal.lines)
    assert "20 × 2, 21 × 1, 22 × 1" in text
    assert "Roll count: 4" in text
    assert "Worst case KO rolls at 22 HP: 1/4 (25.0%)" in text
    assert "Best case KO rolls at 21 HP: 2/4 (50.0%)" in text
    assert "not a critical hit" in text
    critical = inspect_rolls(result, "critical")
    assert "30–32 HP (30.0–32.0%)" in critical.primary
    assert "critical-hit probabilities" in "\n".join(critical.lines)


def test_rounded_hp_and_exact_hp_have_separate_scopes():
    hp = hp_interval_from_percent(50, 202)
    result = result_with(normal=(hp.low - 1, hp.low, hp.high, hp.high + 1), hp=hp)
    text = "\n".join(inspect_rolls(result).lines)
    assert f"Candidate HP interval: {hp.low}–{hp.high} / 202" in text
    assert f"Worst case KO rolls at {hp.high} HP:" in text
    assert f"Best case KO rolls at {hp.low} HP:" in text
    exact = result_with(hp=HpInterval(21, 21, 100, exact=True))
    assert "Exact HP KO rolls at 21 HP: 2/4 (50.0%)" in inspect_rolls(exact).lines


@pytest.mark.parametrize("mode", ["normal", "critical"])
def test_status_immunity_unsupported_and_multihit_do_not_invent_rolls(mode):
    base = result_with()
    cases = ((replace(base, status_move=True), "Status move"),
             (replace(base, feasibility=Feasibility(type_immune=True, immune_reason="type")), "No effect"),
             (replace(base, unsupported=("unsupported_mechanic",)), "unsupported_mechanic"),
             (replace(base, notes=("multihit_single_hit_rolls",)), "total move damage is not modeled"),
             (replace(base, selected=replace(base.selected, notes=("multihit_single_hit_rolls",))), "total move damage is not modeled"))
    for result, status in cases:
        detail = inspect_rolls(result, mode)
        assert status in detail.primary
        assert not any(line.startswith(("Rolls (", "Roll count:", "Worst case", "Exact HP")) for line in detail.lines)


def test_missing_and_empty_critical_data_never_reuse_normal_rolls():
    for distribution in (None, RollDistribution((), 100)):
        base = result_with()
        result = replace(base, selected=replace(base.selected, crit_distribution=distribution))
        critical = inspect_rolls(result, "critical")
        assert "Critical damage unavailable" in critical.primary
        assert not any(line.startswith("Rolls (") for line in critical.lines)
        assert "20–22 HP" in inspect_rolls(result).primary
    with pytest.raises(ValueError):
        inspect_rolls(result_with(), "invalid")


def test_fixed_damage_and_unknown_remaining_hp_keep_their_actual_scope():
    base = result_with(normal=(50,), critical=(50,))
    candidate = replace(base.selected, target_hp=None)
    detail = inspect_rolls(replace(base, selected=candidate, candidates=(candidate,)))
    assert "Roll count: 1" in detail.lines
    assert "Remaining HP unknown; KO roll counts unavailable." in detail.lines
    assert not any("KO rolls at" in line for line in detail.lines)


def test_critical_envelope_uses_each_candidate_distribution_without_population_probability():
    base = result_with()
    other = replace(base.selected, candidate_id="other", weight=0.99,
                    crit_distribution=RollDistribution((60, 80), 200))
    missing = replace(other, candidate_id="missing", crit_distribution=None)
    result = replace(base, candidates=(base.selected, other, missing),
                     ko=KoAssessment(probability=0.99, probability_basis="weighted_candidates"))
    detail = inspect_rolls(result, "critical")
    assert "Across modeled candidates (2/3 available): 30.0–40.0%" in detail.lines
    assert "This envelope is a range, not a KO probability." in detail.lines
    assert "Unlisted sets are not excluded." in detail.lines
    assert "99%" not in "\n".join(detail.lines)


def test_survival_effects_are_not_silently_upgraded_to_guaranteed_ko():
    result = replace(result_with(), feasibility=Feasibility(survival_modifiers=("Focus Sash",)))
    assert "KO counts compare damage with HP; survival or interception effects may prevent a KO." in inspect_rolls(result).lines


def test_immune_alternative_contributes_zero_to_envelope_without_invented_rolls():
    base = result_with()
    immune = replace(base.selected, candidate_id="immune", immune=True, distribution=None, crit_distribution=None)
    detail = inspect_rolls(replace(base, candidates=(base.selected, immune)), "critical")
    assert "Across modeled candidates (2/2 available): 0.0–32.0%" in detail.lines
    assert "Immune candidates contribute zero damage to this range." in detail.lines
    assert "Roll count: 4" in detail.lines


@pytest.fixture(scope="module", params=["singles", "doubles"])
def engine_view(request):
    from src.battle_helper.dex import get_dex
    from src.battle_helper.spec import snapshot_from_spec
    from src.battle_helper.ui.requests import AnalysisRequest
    from src.battle_helper.ui.worker import AnalysisWorker
    format_id = REGULATION.singles_format if request.param == "singles" else REGULATION.doubles_format
    spec = {"session_id": "roll-inspection", "battle_id": "roll-inspection", "format_id": format_id,
            "our_team": [{"species": "Milotic", "nature": "Modest", "ability": "Competitive",
                          "stat_points": {"hp": 32, "spa": 32}, "moves": ["Ice Beam", "Protect"]}],
            "us": {"A": {"species": "Milotic", "hp_percent": 100}},
            "them": {"A": {"species": "Milotic", "hp_percent": 50, "revealed_moves": ["Ice Beam"]}}}
    built = snapshot_from_spec(spec, get_dex(format_id=format_id))
    worker = AnalysisWorker(format_id=format_id)
    worker.initialize()
    assert worker._service is not None
    analysis_request = AnalysisRequest(1, 1, built.snapshot, own_sets=built.own_sets, source_kind="recorded")
    view = worker._analyze(analysis_request)
    assert view.receipt and not view.engine_error and not view.advice_blocked
    yield worker, analysis_request, view, spec
    worker.shutdown()


def test_engine_normal_critical_outgoing_incoming_and_copy(engine_view):
    worker, request, view, _ = engine_view
    identities = [next(cell.view_id for rows in view.damage_by_attacker.values() for row in rows
                       for cell in row.cells if cell.move_id == "icebeam"),
                  next(row.view_id for group in view.threats_by_defender.values() for row in group.revealed)]
    engine_requests = worker._service.engine.health().requests
    for identity in identities:
        result = view.result_for_cell(identity)
        assert result.selected.distribution.rolls != result.selected.crit_distribution.rolls
        normal, critical = detail_for_cell(view, identity), detail_for_cell(view, identity, "critical")
        assert normal.primary != critical.primary
        assert "Detail mode: Critical" in critical.copy_text
        assert "Detail mode: Normal" not in critical.copy_text
        assert "not critical-hit probabilities" in critical.copy_text
        assert view.receipt.receipt_id in critical.copy_text
        assert "weighted_candidates" not in critical.copy_text
    assert worker._service.engine.health().requests == engine_requests
    assert request.snapshot.context_fingerprint() == view.fingerprint


def test_engine_critical_ignores_negative_attack_positive_defense_and_light_screen(engine_view):
    from src.battle_helper.spec import snapshot_from_spec
    from src.battle_helper.engine.context import ContextBuilder
    worker, request, view, plain_spec = engine_view
    service = worker._service
    plain_spec = copy.deepcopy(plain_spec)
    scenarios = [plain_spec]
    for modification in ("attacker", "defender", "screen", "combined"):
        spec = copy.deepcopy(plain_spec)
        if modification in ("attacker", "combined"):
            spec["us"]["A"]["boosts"] = {"spa": -2}
        if modification in ("defender", "combined"):
            spec["them"]["A"]["boosts"] = {"spd": 2}
        if modification in ("screen", "combined"):
            spec["field"] = {"them_side": {"lightscreen": 4}}
        scenarios.append(spec)
    distributions = []
    for spec in scenarios:
        built = snapshot_from_spec(spec, service.dex)
        payload, _, _ = ContextBuilder(service.dex).build(built.snapshot, own_sets=built.own_sets)
        handle = service.engine.create_context(payload)
        try:
            distributions.append(service.engine.damage(handle["context_id"], [{"query_id": "critical-bypass", "move": "Ice Beam",
                "attacker": built.snapshot.actives_for("us")[0].entity_id, "target": built.snapshot.actives_for("them")[0].entity_id}])[0])
        finally:
            service.engine.release_context(handle["context_id"])
    for modified in distributions[1:]:
        assert max(modified["rolls"]) < max(distributions[0]["rolls"])
        assert modified["crit_rolls"] == distributions[0]["crit_rolls"]


def test_real_status_move_and_legacy_missing_analysis_keep_explicit_status(engine_view):
    _, _, view, _ = engine_view
    status_id = next(cell.view_id for rows in view.damage_by_attacker.values() for row in rows
                     for cell in row.cells if cell.move_id == "protect")
    for mode in ("normal", "critical"):
        detail = detail_for_cell(view, status_id, mode)
        assert "Status move; no damage rolls" in detail.primary
        assert not any(line.startswith("Roll count:") for line in detail.body_lines)
    identity = next(cell.view_id for rows in view.damage_by_attacker.values() for row in rows
                    for cell in row.cells if cell.move_id == "icebeam")
    legacy = replace(view, analysis=None, receipt=None)
    assert detail_for_cell(legacy, identity).primary == legacy.find_cell(identity).primary_text
    assert detail_for_cell(legacy, identity, "critical").primary == "Critical damage unavailable"


def test_qt_mode_toggle_keeps_grid_observed_board_receipt_overlay_and_engine_unchanged(engine_view, tmp_path, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication
    import config.helper_paths as paths
    from src.battle_helper.ui.controller import HelperController
    from src.battle_helper.ui.main_window import CompanionWindow
    from src.battle_helper.ui.overlay import CompactOverlay
    monkeypatch.setattr(paths, "user_root", lambda: tmp_path)
    app = QApplication.instance() or QApplication([])
    worker, request, view, _ = engine_view
    controller = HelperController(start_worker=False, metadata_offline=True)
    window = CompanionWindow(controller)
    try:
        controller._swap(view)
        window.overlay = CompactOverlay()
        window.overlay.apply_presentation(view, "")
        fingerprint = request.snapshot.context_fingerprint()
        requests = worker._service.engine.health().requests
        revision = controller.gate.revision
        identity = next(cell.view_id for rows in view.damage_by_attacker.values() for row in rows
                        for cell in row.cells if cell.move_id == "icebeam")
        grid = tuple(cell.primary_text for rows in view.damage_by_attacker.values() for row in rows for cell in row.cells)
        window._inspect_cell(identity)
        normal_overlay = (window.overlay._target_a.text(), window.overlay._target_b.text())
        QTest.keyClick(window._detail_hit_mode, Qt.Key_Down)
        assert window._detail_hit_mode.currentData() == "critical"
        assert (window.overlay._target_a.text(), window.overlay._target_b.text()) == normal_overlay
        assert "Critical:" in window._detail_primary.text()
        window._copy_detail()
        assert "Detail mode: Critical" in QApplication.clipboard().text()
        window._tabs_widget.setCurrentIndex(1)
        incoming = next(iter(window._threat_row_widgets))
        window._inspect_cell(incoming)
        assert "Critical:" in window._detail_primary.text()
        QTest.keyClick(window._detail_hit_mode, Qt.Key_Up)
        assert window._detail_hit_mode.currentData() == "normal"
        window._copy_detail()
        assert "Detail mode: Normal" in QApplication.clipboard().text()
        assert "Detail mode: Critical" not in QApplication.clipboard().text()
        assert window._presentation is view and window._presentation.receipt is view.receipt
        assert view.find_cell(incoming).primary_text in window.overlay._target_a.text()
        assert controller.gate.revision == revision
        assert worker._service.engine.health().requests == requests
        assert request.snapshot.context_fingerprint() == fingerprint
        assert grid == tuple(cell.primary_text for rows in view.damage_by_attacker.values() for row in rows for cell in row.cells)
        retained = controller._keep_calculation_envelope(replace(view, analysis=None, receipt=None), view)
        window.apply_presentation(retained)
        window._detail_hit_mode.setCurrentIndex(1)
        assert window._current_copy == detail_for_cell(view, incoming, "critical").copy_text
        assert retained.receipt is view.receipt and retained.analysis is view.analysis
        assert controller.receipt_recorder.status().queued == 0
        window._inspect_speed(view.speed_cells[0].view_id)
        assert window._detail_hit_mode.isHidden()
        # Optional receipt capture can fail while valid analysis keeps arriving.
        # Critical-only changes must still refresh an unchanged normal grid.
        no_receipt = replace(view, receipt=None)
        window.apply_presentation(no_receipt)
        window._inspect_cell(identity)
        window._detail_hit_mode.setCurrentIndex(1)
        result = view.result_for_cell(identity)
        changed_result = replace(result, selected=replace(result.selected,
            crit_distribution=RollDistribution((777,), result.selected.distribution.max_hp)))
        updated = replace(no_receipt, analysis=replace(view.analysis,
            outgoing=tuple(changed_result if old is result else old for old in view.analysis.outgoing)))
        window.apply_presentation(updated)
        assert "777–777" in window._detail_primary.text()
    finally:
        window.close()


def test_roll_captions_translate_in_every_language_without_changing_normal_type(engine_view):
    from string import Formatter
    from PySide6.QtWidgets import QApplication
    from src.battle_helper.localization import LANGUAGES, localize_names
    from src.battle_helper.ui.localization import catalog, install_localization, tr
    app = QApplication.instance() or QApplication([])
    text = "\n".join(inspect_rolls(result_with(), "critical").lines)
    try:
        for language in LANGUAGES:
            install_localization(app, language)
            if language == "en":
                continue
            translations = catalog(language)
            rendered = tr(text)
            assert translations["Critical hit"] in rendered
            assert translations["KO roll fractions assume the move connects and a critical hit occurs; they are not critical-hit probabilities."] in rendered
            assert translations["Selected candidate rolls only; candidate weights are not applied."] in rendered
            assert "Worst case KO rolls at" not in rendered
            assert tr("Normal") == localize_names("Normal", language)
            for source, translated in translations.items():
                fields = lambda text: {f for _, f, _, _ in Formatter().parse(text) if f is not None}
                assert fields(source) == fields(translated)
    finally:
        install_localization(app, "en")
