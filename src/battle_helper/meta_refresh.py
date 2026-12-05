"""Dedicated direct-upstream I/O coordinator for live desktop sessions.

Construction, imports, offline calculations and replay never start a request.
Only ``activate_format`` on a live desktop feed starts the background thread.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import threading
from typing import Callable, Iterable

from config.regulation import REGULATION
from .meta_cache import MetaCache
from .providers.champions_battle_data import normalize_species_id
from .upstream_data import FetchCancelled, FetchError, UpstreamClient

FETCH_BUDGET = 24
EXPANSION_BUDGET = 8
FAILURE_COOLDOWN_SECONDS = 5 * 60
INDEX_KEY = ("", "")


def api_format(format_id: str) -> str:
    if format_id == REGULATION.singles_format:
        return "Singles"
    if format_id == REGULATION.doubles_format:
        return "Doubles"
    raise ValueError("Unsupported ranked helper format")


@dataclass(frozen=True)
class RefreshEvent:
    phase: str  # queued, fetching, updated, cached, missing, failed, stopped
    battle_format: str = ""
    species_id: str = ""
    detail: str = ""


class MetaRefreshCoordinator:
    def __init__(self, *, cache: MetaCache | None = None,
                 client_factory: Callable[[threading.Event], UpstreamClient] | None = None,
                 on_event: Callable[[RefreshEvent], None] | None = None,
                 fetch_budget: int = FETCH_BUDGET, expansion_budget: int = EXPANSION_BUDGET,
                 offline: bool = False):
        if fetch_budget < 0 or expansion_budget < 0:
            raise ValueError("Invalid refresh budget")
        self.cache = cache or MetaCache()
        self.client_factory = client_factory or (lambda cancel: UpstreamClient(cancel=cancel))
        self.on_event = on_event or (lambda event: None)
        self.fetch_budget = fetch_budget
        self.expansion_budget = expansion_budget
        self.offline = offline
        self._cancel = threading.Event()
        self._condition = threading.Condition()
        self._pending: set[tuple[str, str]] = set()
        self._queue: list[tuple[int, int, str, str]] = []
        self._serial = 0
        self._thread: threading.Thread | None = None
        self._active_formats: set[str] = set()
        self._attempted = 0
        self._expanded = 0

    def _emit(self, phase: str, battle_format: str = "", species_id: str = "", detail: str = "") -> None:
        self.on_event(RefreshEvent(phase, battle_format, species_id, detail))

    def _enqueue(self, battle_format: str, species_id: str, priority: int) -> None:
        key = (battle_format, species_id)
        with self._condition:
            if self._cancel.is_set() or key in self._pending:
                return
            self._pending.add(key)
            self._serial += 1
            heapq.heappush(self._queue, (priority, self._serial, battle_format, species_id))
            self._condition.notify()

    def activate_format(self, format_id: str, *, imported: Iterable[str] = ()) -> None:
        """The only automatic start path; called when a live feed is selected."""
        if self.offline or self._cancel.is_set():
            return
        battle_format = api_format(format_id)
        self._active_formats.add(battle_format)
        self._enqueue(*INDEX_KEY, priority=0)
        for species in imported:
            self.queue_species(battle_format, species, priority=1)
        for species in self.cache.relevant(battle_format):
            self.queue_species(battle_format, species, priority=2)
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="helper-meta-refresh", daemon=True)
            self._thread.start()

    def queue_species(self, battle_format: str, species: str, *, priority: int = 0) -> None:
        if self.offline or self._cancel.is_set() or battle_format not in ("Singles", "Doubles"):
            return
        species_id = normalize_species_id(species)
        if not species_id or not species_id.isascii() or not species_id.isalnum() or len(species_id) > 64:
            return
        self._enqueue(battle_format, species_id, priority)

    def queue_observed(self, format_id: str, species: Iterable[str]) -> None:
        if self.offline:
            return
        battle_format = api_format(format_id)
        if battle_format not in self._active_formats:
            return
        for item in species:
            self.queue_species(battle_format, item)

    def expand_coverage(self, format_id: str, species: Iterable[str]) -> None:
        """Optional idle work from a trusted priority list, never alphabetic."""
        if self.offline:
            return
        battle_format = api_format(format_id)
        if battle_format not in self._active_formats:
            return
        for item in species:
            if self._expanded >= self.expansion_budget:
                break
            before = len(self._pending)
            self.queue_species(battle_format, item, priority=3)
            if len(self._pending) > before:
                self._expanded += 1

    def _run(self) -> None:
        client = self.client_factory(self._cancel)
        while not self._cancel.is_set():
            with self._condition:
                while not self._queue and not self._cancel.is_set():
                    self._condition.wait(timeout=1.0)
                if self._cancel.is_set():
                    break
                _, _, battle_format, species_id = heapq.heappop(self._queue)
                self._pending.discard((battle_format, species_id))
            try:
                if not battle_format:
                    self._refresh_index(client)
                else:
                    self._refresh_species(client, battle_format, species_id)
            except FetchCancelled:
                break
            except Exception as exc:
                # A bad record or full disk should not kill the I/O worker.
                self._emit("failed", battle_format, species_id, str(exc).splitlines()[0][:160])
        self._emit("stopped")

    def _refresh_index(self, client: UpstreamClient) -> None:
        status, cached = self.cache.get_index()
        if status == "fresh":
            self._emit("cached", detail="index")
            return
        if self.cache.index_cooldown_until() > self.cache.now() or not self.cache.claim_index():
            self._emit("cached" if cached else "missing", detail="index waiting for retry")
            return
        try:
            # Another instance may have populated it immediately before claim.
            if self.cache.get_index()[0] == "fresh":
                return
            self._emit("fetching", detail="index")
            index = client.index()
            self.cache.put_index(index)
            self._emit("updated", detail="index")
        except (FetchError, ValueError) as exc:
            self.cache.set_index_cooldown(self.cache.now() + (getattr(exc, "retry_after", None) or FAILURE_COOLDOWN_SECONDS))
            self._emit("failed", detail=f"index: {str(exc)[:120]}")
        finally:
            self.cache.release_index()

    def _refresh_species(self, client: UpstreamClient, battle_format: str, species_id: str) -> None:
        self.cache.remember(battle_format, species_id)
        current = self.cache.get(battle_format, species_id, touch=False)
        if current.status in ("fresh", "negative"):
            self._emit("cached", battle_format, species_id, current.status)
            return
        if self._attempted >= self.fetch_budget:
            self._emit("missing" if current.entry is None else "cached", battle_format, species_id, "session request budget reached")
            return
        if self.cache.cooldown_until(battle_format, species_id) > self.cache.now():
            self._emit("cached" if current.entry else "missing", battle_format, species_id, "retry cooldown")
            return
        index_status, index = self.cache.get_index()
        if index is None:
            self._emit("cached" if current.entry else "missing", battle_format, species_id, "index unavailable")
            return
        indexed = {}
        for row in index["pokemon"]:
            resolved = normalize_species_id(row.get("name"), showdown_id=row.get("showdownId"))
            if resolved:
                indexed[resolved] = row
        row = indexed.get(species_id)
        if row is None:
            self.cache.put_negative(battle_format, species_id, "not_in_index")
            self._emit("missing", battle_format, species_id, "not in index")
            return
        sources = row.get("battleDataCsvs") or []
        if not any(source.get("season") == "Current" and source.get("format") == battle_format for source in sources):
            self.cache.put_negative(battle_format, species_id, "not_in_format")
            self._emit("missing", battle_format, species_id, "no current data for format")
            return
        if not self.cache.claim(battle_format, species_id):
            self._emit("cached" if current.entry else "missing", battle_format, species_id, "another instance fetching")
            return
        try:
            if self.cache.get(battle_format, species_id, touch=False).status == "fresh":
                return
            self._attempted += 1
            self._emit("fetching", battle_format, species_id)
            route = None if row.get("showdownId") else str(row.get("slug") or row.get("battleName") or "")
            payload = client.battle(battle_format, species_id, route=route)
            self.cache.put(battle_format, species_id, payload, row,
                           source_timestamp=str(index.get("generatedAt") or ""),
                           data_version=str(index.get("dataVersion") or ""))
            self._emit("updated", battle_format, species_id)
        except FetchError as exc:
            if exc.permanent and "HTTP 404" in str(exc):
                if current.entry is None:
                    self.cache.put_negative(battle_format, species_id, "HTTP 404")
                else:
                    self.cache.set_cooldown(battle_format, species_id,
                                            self.cache.now() + self.cache.negative_ttl)
            else:
                self.cache.set_cooldown(battle_format, species_id,
                                        self.cache.now() + (exc.retry_after or FAILURE_COOLDOWN_SECONDS))
            self._emit("failed", battle_format, species_id, str(exc)[:120])
        except ValueError as exc:
            self.cache.set_cooldown(battle_format, species_id, self.cache.now() + FAILURE_COOLDOWN_SECONDS)
            self._emit("failed", battle_format, species_id, str(exc)[:120])
        finally:
            self.cache.release(battle_format, species_id)

    def close(self, timeout: float = 12.0) -> bool:
        self._cancel.set()
        with self._condition:
            self._condition.notify_all()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout)
        return self._thread is None or not self._thread.is_alive()
