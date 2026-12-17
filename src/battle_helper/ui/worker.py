"""Worker-thread owner of BattleHelperService and the warm Node engine."""

from __future__ import annotations
import time

from PySide6.QtCore import QObject, Signal, Slot

from .presentation import HelperPresentation, analysis_has_confirmed_matchup, analysis_ready, build_presentation
from .requests import AnalysisRequest


class AnalysisWorker(QObject):
    """Constructed on the GUI thread, then moved onto a QThread.

    The worker is the only object that constructs, uses, and closes the
    :class:`BattleHelperService` and its Node engine.
    """

    ready = Signal()
    failed = Signal(str)
    finished = Signal(object)
    metadataStatus = Signal(str)

    def __init__(self, *, helper_config=None, showdown=None, format_id=None, battle_data_path=None) -> None:
        super().__init__()
        self._service = None
        self._closed = False
        self._config = helper_config
        self._showdown = showdown
        self._format_id = format_id
        self._battle_data_path = battle_data_path
        self._pinned_battle_key = None
        self._last_metric_at = 0.0

    def _explicit_provider(self):
        if not self._battle_data_path:
            return None
        from ..providers.champions_battle_data import load_champions_battle_data
        provider = load_champions_battle_data(self._battle_data_path)
        if provider is None:
            raise ValueError("Explicit battle-data file is unavailable or invalid")
        return provider

    @Slot()
    def initialize(self) -> None:
        if self._closed:
            return
        if self._service is not None:
            self.ready.emit()
            return
        engine = None
        try:
            from src.battle_helper.dex import get_dex
            from src.battle_helper.engine import ChampionsEngine
            from src.battle_helper.service import BattleHelperService, HelperConfig

            dex = get_dex(format_id=self._format_id)
            engine = ChampionsEngine(showdown_dir=self._showdown, format_id=dex.format_id)
            self._service = BattleHelperService(
                engine=engine,
                dex=dex,
                config=self._config or HelperConfig(),
                battle_data=self._explicit_provider(),
            )
            self.metadataStatus.emit("Direct upstream metadata: local cache ready; no startup request")
            self.ready.emit()
        except Exception as exc:
            if engine is not None:
                engine.close()
            self.failed.emit(str(exc))

    @Slot(object)
    def run_request(self, request: AnalysisRequest) -> None:
        if self._closed:
            return
        self.finished.emit(self._analyze(request))

    def _analyze(self, request: AnalysisRequest) -> HelperPresentation:
        snapshot = request.snapshot
        if snapshot is None:
            return build_presentation(
                switch_options=request.switch_options,
                switch_selected=request.switch_selected,
                snapshot=None,
                source_health=request.source_health,
                source_kind=request.source_kind,
                source_name=request.source_name,
                replay_index=request.replay_index,
                replay_count=request.replay_count,
                request_revision=request.revision,
                source_generation=request.source_generation,
                frozen=request.frozen,
                ui_mode=request.ui_mode,
                issues=request.issues,
            )
        if snapshot.format_id != getattr(getattr(self._service, "dex", None), "format_id", None):
            replacement_engine = None
            try:
                from ..dex import get_dex
                from ..engine import ChampionsEngine
                from ..service import BattleHelperService, HelperConfig
                dex = get_dex(format_id=snapshot.format_id)
                replacement_engine = ChampionsEngine(showdown_dir=self._showdown, format_id=dex.format_id)
                replacement = BattleHelperService(engine=replacement_engine, dex=dex, config=self._config or HelperConfig(),
                    battle_data=self._explicit_provider())
                previous, self._service = self._service, replacement
                self._pinned_battle_key = None
                if previous is not None:
                    try:
                        previous.close()
                    except Exception:
                        pass
            except Exception as exc:
                if replacement_engine is not None:
                    replacement_engine.close()
                return build_presentation(
                    switch_options=request.switch_options,
                    switch_selected=request.switch_selected,
                    snapshot=snapshot, source_health=request.source_health,
                    source_kind=request.source_kind, source_name=request.source_name,
                    replay_index=request.replay_index, replay_count=request.replay_count,
                    request_revision=request.revision, source_generation=request.source_generation,
                    frozen=request.frozen, ui_mode=request.ui_mode, engine_error=str(exc), issues=request.issues)
        self._pin_battle_data(request)
        service = self._service
        if service is None:
            return build_presentation(
                switch_options=request.switch_options,
                switch_selected=request.switch_selected,
                snapshot=snapshot,
                source_health=request.source_health,
                source_kind=request.source_kind,
                source_name=request.source_name,
                replay_index=request.replay_index,
                replay_count=request.replay_count,
                request_revision=request.revision,
                source_generation=request.source_generation,
                frozen=request.frozen,
                ui_mode=request.ui_mode,
                engine_error="Champions engine is not ready. Retry after the worker starts.",
                issues=request.issues,
            )

        if not analysis_ready(snapshot, request.issues, request.source_health):
            return build_presentation(
                switch_options=request.switch_options,
                switch_selected=request.switch_selected,
                snapshot=snapshot,
                source_health=request.source_health,
                source_kind=request.source_kind,
                source_name=request.source_name,
                replay_index=request.replay_index,
                replay_count=request.replay_count,
                request_revision=request.revision,
                source_generation=request.source_generation,
                frozen=request.frozen,
                ui_mode=request.ui_mode,
                issues=request.issues,
            )
        try:
            service.state.selected_bundle_id = request.selected_bundle_id
            hypotheses = service.hypotheses_for(snapshot)
            bundles = service.bundles_for(snapshot, hypotheses)
            from ..mega_scenarios import (
                apply_mega_choices, available_mega_choices,
                calculate_mega_speed_variants, selected_mega_choices,
            )
            mega_options = available_mega_choices(snapshot, service.dex, request.own_sets)
            mega_selected = selected_mega_choices(mega_options, request.mega_choices, snapshot)
            calculation_snapshot, calculation_bundles = apply_mega_choices(
                snapshot, bundles, mega_options, mega_selected,
            )
            analysis = service.analyze(
                calculation_snapshot,
                own_sets=request.own_sets,
                bundles=calculation_bundles,
                hypotheses=hypotheses,
            )
            now = time.monotonic()
            if now - self._last_metric_at >= 30:
                from ..telemetry import mark
                mark("analysis_sample" if self._last_metric_at else "first_advice_computed", timings_ms=dict(analysis.timings_ms))
                self._last_metric_at = now
            shown_ids = set(analysis.speed.analyzed_bundle_ids)
            if not shown_ids:
                shown_ids = set(analysis.speed.posterior_bundle_ids)
            if shown_ids:
                posterior_bundles = tuple(
                    bundle for bundle in calculation_bundles if bundle.bundle_id in shown_ids
                )
            else:
                rejected = set(analysis.speed.rejected_bundle_ids)
                posterior_bundles = tuple(
                    bundle for bundle in calculation_bundles if bundle.bundle_id not in rejected
                )
            selected = request.selected_bundle_id
            if selected not in {bundle.bundle_id for bundle in posterior_bundles}:
                selected = posterior_bundles[0].bundle_id if posterior_bundles else ""
            selected_bundle = next(
                (bundle for bundle in bundles if bundle.bundle_id == selected),
                bundles[0] if bundles else None,
            )
            mega_speed_variants = calculate_mega_speed_variants(
                service, snapshot, selected_bundle, request.own_sets,
                mega_options, mega_selected,
            )
            presentation = build_presentation(
                switch_options=request.switch_options,
                switch_selected=request.switch_selected,
                snapshot=snapshot,
                analysis=analysis,
                bundles=posterior_bundles,
                hypotheses=hypotheses,
                selected_bundle_id=selected,
                mega_options=mega_options,
                mega_selected=mega_selected,
                mega_speed_variants=mega_speed_variants,
                source_health=request.source_health,
                source_kind=request.source_kind,
                source_name=request.source_name,
                replay_index=request.replay_index,
                replay_count=request.replay_count,
                request_revision=request.revision,
                source_generation=request.source_generation,
                frozen=request.frozen,
                ui_mode=request.ui_mode,
                issues=request.issues,
                dex=service.dex,
            )
            if analysis.calculation_inputs is not None and not presentation.advice_blocked and analysis_has_confirmed_matchup(analysis):
                from dataclasses import replace
                from ..calculation_receipts import make_receipt
                try:
                    receipt = make_receipt(analysis.calculation_inputs, request.observed_snapshot or snapshot,
                        revision=request.revision, source_generation=request.source_generation,
                        source_kind=request.source_kind, mega_choices=mega_selected,
                        switch_choices=request.switch_selected, effective_fingerprint=analysis.input_fingerprint)
                    presentation = replace(presentation, receipt=receipt)
                except Exception:
                    # Existing details explicitly say the receipt inputs are unavailable.
                    # Keep the valid calculation when optional receipt capture fails.
                    pass
            return presentation
        except Exception as exc:
            return build_presentation(
                switch_options=request.switch_options,
                switch_selected=request.switch_selected,
                snapshot=snapshot,
                source_health=request.source_health,
                source_kind=request.source_kind,
                source_name=request.source_name,
                replay_index=request.replay_index,
                replay_count=request.replay_count,
                request_revision=request.revision,
                source_generation=request.source_generation,
                frozen=request.frozen,
                ui_mode=request.ui_mode,
                engine_error=str(exc),
                issues=request.issues,
            )

    def _pin_battle_data(self, request: AnalysisRequest) -> None:
        """Live cache updates become visible only on a new validated battle key."""
        snapshot = request.snapshot
        if (snapshot is None or request.source_kind != "live" or self._battle_data_path
                or getattr(self._config, "include_meta_fallback", True) is False
                or snapshot.match_stage not in ("preview", "battle") or not snapshot.battle_id):
            return
        key = (snapshot.session_id, snapshot.battle_id, snapshot.lifecycle_epoch, snapshot.format_id)
        if key == self._pinned_battle_key or self._service is None:
            return
        from ..providers.champions_battle_data import load_champions_battle_data
        from ..meta_refresh import api_format
        try:
            provider = load_champions_battle_data(battle_format=api_format(snapshot.format_id))
            self._service.set_battle_data(provider)
            self._pinned_battle_key = key
        except (OSError, ValueError) as exc:
            self._service.set_battle_data(None)
            self._pinned_battle_key = key
            self.metadataStatus.emit(f"Direct metadata cache unavailable: {exc}")

    @Slot()
    def shutdown(self) -> None:
        self._closed = True
        service, self._service = self._service, None
        if service is not None:
            try:
                service.close()
            except Exception:
                pass
