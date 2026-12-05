"""Source lifecycle, request revision, and selection that survives updates."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

from PySide6.QtCore import QObject, QThread, QTimer, Qt, Signal, Slot

from src.battle_helper.dex import get_dex
from src.battle_helper.observation_adapter import SpecSnapshotSource, replay_source
from src.battle_helper.spec import load_spec

from .presentation import (
    HelperPresentation,
    SourceKind,
    UiMode,
    analysis_has_confirmed_matchup,
    analysis_ready,
    build_presentation,
    empty_presentation,
    infer_source_kind,
    refresh_health,
)
from .requests import AnalysisRequest, RequestGate, board_identity
from .worker import AnalysisWorker
from .refresh_trace import trace
from ..meta_refresh import MetaRefreshCoordinator, RefreshEvent, api_format
from ..switch_preview import available_switch_options, selected_switch_choices, apply_switch_choices

EXAMPLE_SPEC = Path("src/battle_helper/resources/example_board.json")


class HelperController(QObject):
    presentationChanged = Signal(object)
    busyChanged = Signal(bool)
    engineReady = Signal()
    engineFailed = Signal(str)
    metadataStatus = Signal(str)
    metadataEvent = Signal(object)
    languageChanged = Signal(str)
    _submit = Signal(object)
    _shutdownWorker = Signal()

    def __init__(self, parent=None, *, start_worker: bool = True, helper_config=None, showdown=None,
                 format_id=None, battle_data_path=None, metadata_offline: bool = False,
                 language: str = "en") -> None:
        super().__init__(parent)
        from ..localization import validate_language
        self.language = validate_language(language)
        self._direct_path: Path | None = None
        self.gate = RequestGate()
        self._default_format_id = format_id
        self.source: SpecSnapshotSource | None = None
        self.source_kind: SourceKind = "none"
        self.source_name = ""
        self.frozen = False
        self.frozen_presentation: HelperPresentation | None = None
        self.selected_bundle_id = getattr(helper_config, "selected_bundle_id", "")
        self.mega_choices: dict[str, str] = {}
        self.switch_choices: dict[str, str] = {}
        self._mega_battle_key: tuple[str, str, int] | None = None
        self.selected_attacker_id = ""
        self.selected_defender_id = ""
        self.inspected_cell_id = ""
        self.inspected_speed_id = ""
        self.ui_mode: UiMode = "companion"
        self._presentation = empty_presentation()
        self._last_identity = self._presentation.board_identity
        self._closing = False
        self._engine_error = ""
        from config.helper_paths import user_root
        try:
            settings_path = user_root() / "desktop.json"
            raw = settings_path.read_bytes()
            settings = json.loads(raw) if len(raw) <= 16384 else {}
        except (OSError, ValueError):
            settings = {}
        if not isinstance(settings, dict):
            settings = {}
        from ..receipt_store import ReceiptRecorder
        self.receipt_recorder = ReceiptRecorder(user_root(), enabled=settings.get("record_calculation_receipts") is not False)
        self._last_delivered_receipt = None
        self._metadata_forced_offline = (
            metadata_offline or getattr(helper_config, "include_meta_fallback", True) is False
            or battle_data_path is not None
        )
        self._metadata_offline = self._metadata_forced_offline or settings.get("metadata_offline") is True
        self._meta_refresh = MetaRefreshCoordinator(on_event=self._on_refresh_event, offline=self._metadata_offline)
        self._retired_meta_refresh = []
        self._metadata_active_formats: set[str] = set()
        self._metadata_seen_battle = None
        self._metadata_seen_species: set[str] = set()
        self._play_timer = QTimer(self)
        self._play_timer.setInterval(1500)
        self._play_timer.timeout.connect(self.step_forward)
        self._live_timer = QTimer(self)
        self._live_timer.setInterval(400)
        self._live_timer.timeout.connect(self._poll_live)

        self._thread = QThread(self)
        self._worker = AnalysisWorker(helper_config=helper_config, showdown=showdown, format_id=format_id,
                                      battle_data_path=battle_data_path)
        self._worker.moveToThread(self._thread)
        self._worker.ready.connect(self._on_engine_ready)
        self._worker.failed.connect(self._on_engine_failed)
        self._worker.metadataStatus.connect(self.metadataStatus)
        self._worker.finished.connect(self._on_worker_finished)
        self._submit.connect(self._worker.run_request, Qt.QueuedConnection)
        self._shutdownWorker.connect(self._worker.shutdown, Qt.QueuedConnection)
        self._thread.started.connect(self._worker.initialize)
        if start_worker:
            self._thread.start()

    @property
    def presentation(self) -> HelperPresentation:
        return self._presentation

    def close(self) -> None:
        self._closing = True
        self.receipt_recorder.close()
        self._meta_refresh.close()
        for coordinator in self._retired_meta_refresh:
            coordinator.close(timeout=1.0)
        self._play_timer.stop()
        self._live_timer.stop()
        self.gate.stop_intake()
        closer = getattr(self.source, "close", None)
        if callable(closer):
            closer()
        if self._thread.isRunning():
            self._shutdownWorker.emit()
            self._thread.quit()
            if not self._thread.wait(20000):
                self._thread.quit()
                self._thread.wait(2000)

    def open_spec(self, path: Path | str, *, kind: SourceKind | None = None) -> None:
        from ..formats import format_from_specs
        resolved = Path(path)
        spec = load_spec(resolved)
        from ..formats import SINGLES
        requested = "singles" if self._default_format_id == SINGLES and not spec.get("format_id") else "auto"
        dex = get_dex(format_id=format_from_specs((spec,), requested=requested))
        source = SpecSnapshotSource([spec], dex, name=f"spec:{resolved.name}")
        inferred = kind or infer_source_kind(source.name, str(spec.get("source") or ""))
        self._install_source(source, inferred)

    def open_replay(self, path: Path | str) -> None:
        from ..formats import format_from_specs
        from ..spec import load_spec_sequence
        from ..formats import SINGLES
        specs = load_spec_sequence(path)
        requested = "singles" if self._default_format_id == SINGLES and not any(spec.get("format_id") for spec in specs) else "auto"
        dex = get_dex(format_id=format_from_specs(specs, requested=requested))
        source = replay_source(path, dex)
        self._install_source(source, "replay")

    def open_direct_journal(self, path: Path | str) -> None:
        from src.battle_helper.direct_ingress import replay_direct_helper_source

        dex = get_dex()
        source = replay_direct_helper_source(path, dex, language=self.language)
        self._install_source(source, "replay")
        self._direct_path = Path(path)

    def open_direct_follow(self, path: Path | str) -> None:
        from src.battle_helper.direct_ingress import DirectFollowSnapshotSource

        dex = get_dex()
        source = DirectFollowSnapshotSource(path, dex, language=self.language)
        self._install_source(source, "live")
        self._direct_path = Path(path)

    def set_language(self, language: str) -> None:
        """Replace text interpretation as one source generation; reader stays owned."""
        from ..localization import validate_language
        validate_language(language)
        if language == self.language:
            return
        previous_language = self.language
        path, kind = self._direct_path, self.source_kind
        self.language = language
        try:
            if path is not None:
                if kind == "live":
                    self.open_direct_follow(path)
                elif kind == "replay":
                    self.open_direct_journal(path)
        except Exception:
            self.language = previous_language
            raise
        self.languageChanged.emit(language)

    def _poll_live(self) -> None:
        if self.source_kind != "live" or self.frozen or self.source is None:
            return
        self._request_current(clear_candidate=False)

    def load_example(self) -> None:
        from config.settings import ROOT_DIR

        self.open_spec(ROOT_DIR / EXAMPLE_SPEC, kind="recorded")

    def seek(self, index: int) -> None:
        if self.source is None or self.frozen:
            return
        self.source.seek(index)
        self._request_current(clear_candidate=False)

    @property
    def replay_bookmarks(self):
        return tuple(getattr(self.source, "bookmarks", ())) if self.source_kind == "replay" else ()

    def step_forward(self) -> None:
        if self.source is None:
            return
        if self.source.index + 1 >= len(self.source):
            self._play_timer.stop()
            return
        self.seek(self.source.index + 1)

    def step_back(self) -> None:
        if self.source is None:
            return
        self.seek(max(0, self.source.index - 1))

    def set_playing(self, playing: bool) -> None:
        if playing:
            self._play_timer.start()
        else:
            self._play_timer.stop()

    def toggle_freeze(self) -> None:
        if self.frozen:
            self.frozen = False
            restored = self.frozen_presentation
            self.frozen_presentation = None
            if restored is not None:
                self._swap(restored)
            if self.source_kind == "live":
                self._live_timer.start()
            self._request_current(clear_candidate=False)
            return
        self.frozen = True
        self._play_timer.stop()
        self._live_timer.stop()
        self.frozen_presentation = self._presentation
        self._swap(self._with_frozen(self._presentation))

    def select_bundle(self, bundle_id: str) -> None:
        if bundle_id == self.selected_bundle_id:
            return
        self.selected_bundle_id = bundle_id
        if self.frozen:
            return
        self._request_current(clear_candidate=False, bundle_changed=True)

    def select_mega(self, entity_id: str, choice_id: str) -> None:
        if self.frozen or not entity_id or self.mega_choices.get(entity_id, "base") == choice_id:
            return
        chip = self._presentation.chip(entity_id)
        if chip is not None and choice_id != "base":
            for other in (*self._presentation.chips_us, *self._presentation.chips_them):
                if other.side == chip.side and other.entity_id != entity_id:
                    self.mega_choices.pop(other.entity_id, None)
        self.mega_choices[entity_id] = choice_id
        self._request_current(clear_candidate=False, bundle_changed=True, scenario_changed=True)

    def reset_mega_scenarios(self) -> None:
        if self.frozen or not any(choice != "base" for choice in self.mega_choices.values()):
            return
        self.mega_choices.clear()
        self._request_current(clear_candidate=False, bundle_changed=True, scenario_changed=True)

    def select_switch(self, slot: str, entity_id: str) -> None:
        if self.frozen or slot not in self._presentation.switch_options:
            return
        options = self._presentation.switch_options[slot]
        if entity_id and not any(option.entity_id == entity_id for option in options):
            return
        if self.switch_choices.get(slot, "") == entity_id:
            return
        self.switch_choices = {key: value for key, value in self.switch_choices.items()
                               if key != slot and value != entity_id}
        if entity_id:
            self.switch_choices[slot] = entity_id
            self.selected_attacker_id = entity_id
            self.selected_defender_id = entity_id
        self._request_current(clear_candidate=False, bundle_changed=True, scenario_changed=True)

    def reset_switch_preview(self) -> None:
        if self.frozen or not self.switch_choices:
            return
        self.switch_choices.clear()
        self._request_current(clear_candidate=False, bundle_changed=True, scenario_changed=True)

    def select_attacker(self, entity_id: str) -> None:
        self.selected_attacker_id = entity_id

    def select_defender(self, entity_id: str) -> None:
        self.selected_defender_id = entity_id

    def inspect_cell(self, view_id: str) -> None:
        self.inspected_cell_id = view_id
        self.inspected_speed_id = ""

    def inspect_speed(self, view_id: str) -> None:
        self.inspected_speed_id = view_id
        self.inspected_cell_id = ""

    def retry_engine(self) -> None:
        from PySide6.QtCore import QMetaObject

        QMetaObject.invokeMethod(self._worker, "initialize", Qt.ConnectionType.QueuedConnection)

    def _install_source(self, source: SpecSnapshotSource, kind: SourceKind) -> None:
        previous = self.source
        self._live_timer.stop()
        self.source = source
        self._direct_path = None
        self.source_kind = kind
        self.source_name = source.name
        self.frozen = False
        self.frozen_presentation = None
        self.selected_bundle_id = ""
        self.mega_choices.clear()
        self._mega_battle_key = None
        self.switch_choices.clear()
        self.inspected_cell_id = ""
        self.inspected_speed_id = ""
        self.gate.bump_source()
        self._metadata_active_formats.clear()
        self._metadata_seen_battle = None
        self._metadata_seen_species.clear()
        closer = getattr(previous, "close", None)
        if callable(closer):
            closer()
        source.seek(getattr(source, "preferred_start_index", 0))
        self._request_current(clear_candidate=True)
        if kind == "live":
            self._live_timer.start()

    def _request_current(self, *, clear_candidate: bool, bundle_changed: bool = False,
                         scenario_changed: bool = False) -> None:
        if self._closing or self.source is None:
            return
        built = self.source.latest()
        health = self.source.health()
        snapshot = built.snapshot if built else None
        if snapshot is not None and self.source_kind == "live":
            self._schedule_live_metadata(snapshot)
        if snapshot is not None:
            key = (snapshot.session_id, snapshot.battle_id, snapshot.lifecycle_epoch)
            if self._mega_battle_key != key:
                self.mega_choices.clear()
                self.switch_choices.clear()
                self._mega_battle_key = key
        switch_options = available_switch_options(snapshot)
        self.switch_choices = selected_switch_choices(switch_options, self.switch_choices)
        scenario_changed = scenario_changed or (
            switch_options != self._presentation.switch_options
            or self.switch_choices != self._presentation.switch_selected
        )
        switch_context = dict(switch_options=switch_options, switch_selected=dict(self.switch_choices))
        if snapshot is not None:
            snapshot = apply_switch_choices(snapshot, self.switch_choices)
        if clear_candidate:
            self.selected_bundle_id = ""
        if snapshot is None and not clear_candidate:
            self._swap(
                refresh_health(
                    self._presentation,
                    health,
                    snapshot=None,
                    kind=self.source_kind,
                    frozen=self.frozen,
                    engine_error=self._engine_error,
                )
            )
            return
        if snapshot is not None and snapshot.match_stage == "ended":
            identity = board_identity(snapshot)
            if self._presentation.match_stage == "ended" and identity == self._last_identity:
                if health == self._presentation.source_health and snapshot.sequence == self._presentation.sequence:
                    return
                self._swap(refresh_health(
                    self._presentation, health, snapshot=snapshot,
                    kind=self.source_kind, frozen=self.frozen,
                    engine_error=self._engine_error,
                ))
                return
            self.gate.invalidate_pending()
            self.selected_bundle_id = ""
            self.mega_choices.clear()
            self.selected_attacker_id = ""
            self.selected_defender_id = ""
            self.inspected_cell_id = ""
            self.inspected_speed_id = ""
            self._swap(build_presentation(
                **switch_context,
                snapshot=snapshot,
                source_health=health,
                source_kind=self.source_kind,
                source_name=self.source_name,
                replay_index=self.source.index if self.source else 0,
                replay_count=len(self.source) if self.source else 0,
                request_revision=self.gate.revision,
                source_generation=self.gate.source_generation,
                frozen=self.frozen,
                ui_mode=self.ui_mode,
                engine_error=self._engine_error,
                issues=tuple(built.issues) if built else (),
            ))
            return
        identity = board_identity(snapshot)
        ready = analysis_ready(snapshot, tuple(built.issues) if built else (), health)
        have_analysis = self._presentation.analysis is not None
        if (
            not clear_candidate
            and not bundle_changed
            and not scenario_changed
            and identity == self._last_identity
            and (have_analysis or not ready)
        ):
            health_flags = (
                health.stale,
                health.connected,
                health.integrity_ok,
            )
            previous_health = self._presentation.source_health
            previous_flags = (
                previous_health.stale,
                previous_health.connected,
                previous_health.integrity_ok,
            )
            if (
                health_flags == previous_flags
                and getattr(snapshot, "match_stage", "waiting") == self._presentation.match_stage
                and not self._presentation.previous_board_updating
                and self._presentation.display_state != "calculating"
            ):
                return
            self._swap(
                refresh_health(
                    self._presentation,
                    health,
                    snapshot=snapshot,
                    kind=self.source_kind,
                    frozen=self.frozen,
                    engine_error=self._engine_error,
                    previous_board_updating=False,
                )
            )
            return
        identity_changed = identity != self._last_identity and not bundle_changed
        if self._presentation.analysis is not None and not clear_candidate and not scenario_changed and not bundle_changed:
            updating = build_presentation(
                **switch_context,
                snapshot=snapshot,
                selected_bundle_id=self.selected_bundle_id,
                source_health=health,
                source_kind=self.source_kind,
                source_name=self.source_name,
                replay_index=self.source.index if self.source else 0,
                replay_count=len(self.source) if self.source else 0,
                request_revision=self.gate.revision,
                source_generation=self.gate.source_generation,
                frozen=self.frozen,
                ui_mode=self.ui_mode,
                engine_error=self._engine_error,
                issues=tuple(built.issues) if built else (),
                calculating=True,
            )
            if self._compatible_calculation_frame(self._presentation, updating):
                updating = self._keep_calculation_envelope(updating, self._presentation)
            else:
                self.inspected_cell_id = ""
                self.inspected_speed_id = ""
            self._swap(updating)
        elif identity_changed or scenario_changed or bundle_changed:
            self.inspected_cell_id = ""
            self.inspected_speed_id = ""
            placeholder = build_presentation(
                **switch_context,
                snapshot=snapshot,
                source_health=health,
                source_kind=self.source_kind,
                source_name=self.source_name,
                replay_index=self.source.index if self.source else 0,
                replay_count=len(self.source) if self.source else 0,
                request_revision=self.gate.revision,
                source_generation=self.gate.source_generation,
                frozen=self.frozen,
                ui_mode=self.ui_mode,
                engine_error=self._engine_error,
                issues=tuple(built.issues) if built else (),
                calculating=True,
            )
            self._swap(placeholder)
        request = AnalysisRequest(
            revision=self.gate.next_revision(),
            source_generation=self.gate.source_generation,
            snapshot=snapshot,
            own_sets=built.own_sets if built else {},
            observed_snapshot=built.snapshot if built else None,
            source_health=health,
            source_kind=self.source_kind,
            source_name=self.source_name,
            replay_index=self.source.index if self.source else 0,
            replay_count=len(self.source) if self.source else 0,
            selected_bundle_id=self.selected_bundle_id,
            mega_choices=dict(self.mega_choices),
            **switch_context,
            frozen=self.frozen,
            ui_mode=self.ui_mode,
            issues=tuple(built.issues) if built else (),
        )
        outgoing = self.gate.submit(request)
        if outgoing is not None:
            self.busyChanged.emit(True)
            self._dispatch(outgoing)

    def _dispatch(self, request: AnalysisRequest) -> None:
        self._submit.emit(request)

    def _schedule_live_metadata(self, snapshot) -> None:
        """Only live desktop use queues I/O; the analysis worker stays local."""
        try:
            battle_format = api_format(snapshot.format_id)
        except ValueError:
            return
        if battle_format not in self._metadata_active_formats:
            imported = ()
            try:
                from config.helper_paths import own_team_file
                from ..own_teams import imported_team_file
                from ..spec import load_team_paste
                names = []
                for path in (imported_team_file(), own_team_file(snapshot.format_id)):
                    if path.is_file():
                        names.extend(member.species for member in load_team_paste(path)[0])
                imported = tuple(dict.fromkeys(names))
            except (OSError, ValueError):
                pass
            self._meta_refresh.activate_format(snapshot.format_id, imported=imported)
            self._metadata_active_formats.add(battle_format)
        key = (snapshot.session_id, snapshot.battle_id, snapshot.lifecycle_epoch, snapshot.format_id)
        if key != self._metadata_seen_battle:
            self._metadata_seen_battle = key
            self._metadata_seen_species.clear()
        species = set(snapshot.preview_roster.get("them", ()))
        for mon in snapshot.mons.values():
            if mon.side == "them":
                species.update(mon.species_candidates)
                if mon.species.value:
                    species.add(mon.species.value)
                elif mon.base_species.value:
                    species.add(mon.base_species.value)
        new = species - self._metadata_seen_species
        if new:
            self._meta_refresh.queue_observed(snapshot.format_id, new)
            self._metadata_seen_species.update(new)

    def _on_refresh_event(self, event: RefreshEvent) -> None:
        if self._closing or self._metadata_offline:
            return
        self.metadataEvent.emit(event)
        if event.phase in ("stopped", "cached"):
            return
        subject = event.species_id or event.detail or "index"
        suffix = " (available next battle)" if event.phase == "updated" and event.species_id else ""
        self.metadataStatus.emit(f"Direct upstream {event.battle_format} {subject}: {event.phase}{suffix}".strip())

    @property
    def metadata_offline(self) -> bool:
        return self._metadata_offline

    @property
    def metadata_offline_locked(self) -> bool:
        return self._metadata_forced_offline

    def set_metadata_offline(self, enabled: bool) -> None:
        if self._metadata_forced_offline or enabled == self._metadata_offline:
            return
        old = self._meta_refresh
        old.close(timeout=0.1)
        self._retired_meta_refresh.append(old)
        self._metadata_offline = enabled
        self._meta_refresh = MetaRefreshCoordinator(on_event=self._on_refresh_event, offline=enabled)
        self._metadata_active_formats.clear()
        self._metadata_seen_battle = None
        self._metadata_seen_species.clear()
        if not enabled and self.source_kind == "live" and self.source is not None:
            built = self.source.latest()
            if built is not None:
                self._schedule_live_metadata(built.snapshot)
        self.metadataStatus.emit("Direct upstream metadata: offline" if enabled else "Direct upstream metadata: background refresh enabled")

    @Slot()
    def _on_engine_ready(self) -> None:
        self._engine_error = ""
        self.engineReady.emit()
        if self.source is not None and not self.frozen:
            self._request_current(clear_candidate=False)

    @Slot(str)
    def _on_engine_failed(self, message: str) -> None:
        self._engine_error = message
        self.engineFailed.emit(message)
        if self.source is not None:
            built = self.source.latest()
            self._swap(
                self._with_retained_analysis(
                    build_presentation(
                        snapshot=built.snapshot if built else None,
                        source_health=self.source.health(),
                        source_kind=self.source_kind,
                        source_name=self.source_name,
                        replay_index=self.source.index,
                        replay_count=len(self.source),
                        request_revision=self.gate.revision,
                        source_generation=self.gate.source_generation,
                        frozen=self.frozen,
                        engine_error=message,
                        issues=tuple(built.issues) if built else (),
                    )
                )
            )

    @Slot(object)
    def _on_worker_finished(self, presentation: HelperPresentation) -> None:
        if self._closing:
            return
        accepted, nxt = self.gate.finish(presentation)
        if accepted and not self.frozen:
            incoming = self._with_retained_analysis(presentation)
            if incoming.receipt is not None and not incoming.previous_board_updating:
                receipt = incoming.receipt
                previous = self._last_delivered_receipt
                if (previous is not None and previous.content_key == receipt.content_key
                        and incoming.source_generation == json.loads(previous.delivery_json)["source_generation"]):
                    receipt = previous
                else:
                    receipt = receipt.delivered()
                    self._last_delivered_receipt = receipt
                    try:
                        self.receipt_recorder.offer(receipt, source_kind=incoming.source_kind)
                    except Exception:
                        # Recording has no authority to interrupt controller delivery.
                        self.receipt_recorder.note_failure()
                incoming = replace(incoming, receipt=receipt)
            if incoming.selected_bundle_id:
                self.selected_bundle_id = incoming.selected_bundle_id
            self._remember_selection(incoming)
            self._swap(incoming)
        if nxt is not None:
            self._dispatch(nxt)
        else:
            self.busyChanged.emit(False)

    @staticmethod
    def _compatible_calculation_frame(previous: HelperPresentation, current: HelperPresentation) -> bool:
        """A prior calculation can be shown as Updating only within the same assumptions."""
        def chip_scope(chips):
            return tuple((chip.entity_id, chip.slot, chip.species, chip.form_label,
                          chip.status, chip.fainted, chip.assumed_mega,
                          chip.assumed_mega_label) for chip in chips)

        return bool(
            previous.analysis is not None
            and current.source_health.connected
            and current.source_health.integrity_ok
            and not current.source_health.stale
            and not current.advice_blocked
            and previous.source_generation == current.source_generation
            and (previous.session_id, previous.battle_id, previous.lifecycle_epoch)
            == (current.session_id, current.battle_id, current.lifecycle_epoch)
            and previous.format_id == current.format_id
            and previous.match_stage == current.match_stage
            and previous.conditions == current.conditions
            and previous.selected_bundle_id == current.selected_bundle_id
            and previous.mega_selected == current.mega_selected
            and chip_scope(previous.chips_us) == chip_scope(current.chips_us)
            and chip_scope(previous.chips_them) == chip_scope(current.chips_them)
        )

    @staticmethod
    def _keep_calculation_envelope(current: HelperPresentation, previous: HelperPresentation) -> HelperPresentation:
        """Keep every displayed calculation and its provenance together during a refresh."""
        return replace(
            current,
            previous_board_updating=True,
            analysis=previous.analysis,
            receipt=previous.receipt,
            damage_by_attacker=previous.damage_by_attacker,
            threats_by_defender=previous.threats_by_defender,
            speed_values=previous.speed_values,
            speed_cells=previous.speed_cells,
            trick_room=previous.trick_room,
            trick_room_text=previous.trick_room_text,
            priority_caption=previous.priority_caption,
            mega_options=previous.mega_options,
            mega_selected=previous.mega_selected,
            mega_scenario_label=previous.mega_scenario_label,
            sets=previous.sets,
            selected_bundle_id=previous.selected_bundle_id,
            calculation_mode=previous.calculation_mode,
            population_coverage=previous.population_coverage,
            population_coverage_unit=previous.population_coverage_unit,
            population_coverage_caption=previous.population_coverage_caption,
            assumption_count=previous.assumption_count,
            assumptions=previous.assumptions,
        )

    def _with_retained_analysis(self, presentation: HelperPresentation) -> HelperPresentation:
        if analysis_has_confirmed_matchup(presentation.analysis):
            return presentation
        previous = self._presentation
        if not analysis_has_confirmed_matchup(previous.analysis) or self.source is None:
            return presentation
        if not self._compatible_calculation_frame(previous, presentation):
            return presentation
        return self._keep_calculation_envelope(presentation, previous)

    def _remember_selection(self, presentation: HelperPresentation) -> None:
        ids = {chip.entity_id for chip in presentation.chips_us}
        if self.selected_attacker_id not in ids:
            self.selected_attacker_id = presentation.default_attacker_id()
        if self.selected_defender_id not in ids:
            self.selected_defender_id = presentation.default_defender_id()
        if self.inspected_cell_id and presentation.find_cell(self.inspected_cell_id) is None:
            self.inspected_cell_id = ""
        if self.inspected_speed_id and presentation.find_speed_cell(self.inspected_speed_id) is None:
            self.inspected_speed_id = ""

    def _with_frozen(self, presentation: HelperPresentation) -> HelperPresentation:
        from dataclasses import replace

        return replace(
            presentation,
            frozen=True,
            source_badge="Frozen",
            display_state="frozen",
            footer_left="Frozen · source still monitored",
        )

    def _swap(self, presentation: HelperPresentation) -> None:
        self._presentation = presentation
        self._last_identity = presentation.board_identity
        trace(
            "controller_delivery", source_generation=presentation.source_generation,
            battle_id=presentation.battle_id, epoch=presentation.lifecycle_epoch,
            revision=presentation.request_revision, display_state=presentation.display_state,
            updating=presentation.previous_board_updating,
        )
        self.presentationChanged.emit(presentation)
