"""Bounded client and normalization for Pokémon Champions Battle Data.

No requests are made at import time. Callers own scheduling and persistence.
"""

from __future__ import annotations

import json
import math
import random
import re
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable, Iterable, Mapping

from .providers.champions_battle_data import normalize_species_id
from .stats import STAT_IDS

API_BASE = "https://championsbattledata.com"
USER_AGENT = "PokemonChampBot-BattleHelper/1.0"
MAX_RESPONSE_BYTES = 8 * 1024 * 1024
# The raw index is ~22 MB as of 2026-12 (season M9); validate_index compacts it before caching.
MAX_INDEX_BYTES = 64 * 1024 * 1024
DEFAULT_DELAY_S = 0.35
MAX_ATTEMPTS = 3
FORMATS = ("Singles", "Doubles")

_CATEGORIES = {
    "move": "moves", "held_item": "items", "item": "items",
    "ability": "abilities", "stat_alignment": "natures", "nature": "natures",
    "stat_points": "spreads", "spread": "spreads", "teammate": "teammates",
}
_POINT_FIELDS = {
    "hp_points": "hp", "attack_points": "atk", "defense_points": "def",
    "sp_atk_points": "spa", "sp_def_points": "spd", "speed_points": "spe",
}


class FetchError(RuntimeError):
    def __init__(self, message: str, *, retry_after: float | None = None, permanent: bool = False):
        super().__init__(message)
        self.retry_after = retry_after
        self.permanent = permanent


class FetchCancelled(FetchError):
    pass


def ssl_context() -> ssl.SSLContext:
    try:
        import certifi
    except ImportError:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())


def _finite_json(raw: bytes) -> dict[str, Any]:
    def reject(value: str) -> None:
        raise ValueError(f"Nonfinite JSON number: {value}")

    value = json.loads(raw.decode("utf-8"), parse_constant=reject)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")

    def check(item: Any, depth: int = 0) -> None:
        if depth > 24:
            raise ValueError("JSON nesting exceeds limit")
        if isinstance(item, float) and not math.isfinite(item):
            raise ValueError("Nonfinite JSON number")
        if isinstance(item, dict):
            for key, child in item.items():
                if not isinstance(key, str):
                    raise ValueError("Invalid JSON key")
                check(child, depth + 1)
        elif isinstance(item, list):
            for child in item:
                check(child, depth + 1)
    check(value)
    return value


def _retry_after(value: str | None, now: float) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, min(float(value), 3600.0))
    except ValueError:
        try:
            when = parsedate_to_datetime(value)
            return max(0.0, min(when.timestamp() - now, 3600.0))
        except (TypeError, ValueError, OverflowError):
            return None


def default_transport(url: str, timeout: float, limit: int) -> dict[str, Any]:
    """HTTPS GET with a byte cap, read timeout and whole-response deadline."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != "https" or not parts.hostname or parts.username or parts.password or parts.fragment:
        raise FetchError("An HTTPS URL without credentials is required", permanent=True)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    deadline = time.monotonic() + timeout
    opener = urllib.request.build_opener(_NoRedirect(), urllib.request.HTTPSHandler(context=ssl_context()))
    try:
        with opener.open(request, timeout=min(timeout, 5.0)) as response:
            chunks: list[bytes] = []
            total = 0
            while True:
                if time.monotonic() > deadline:
                    raise FetchError("Response deadline exceeded")
                chunk = response.read(min(65536, limit + 1 - total))
                if not chunk:
                    break
                total += len(chunk)
                if total > limit:
                    raise FetchError("Response exceeds size limit", permanent=True)
                chunks.append(chunk)
        return _finite_json(b"".join(chunks))
    except urllib.error.HTTPError as exc:
        retry = _retry_after(exc.headers.get("Retry-After"), time.time())
        raise FetchError(f"HTTP {exc.code}", retry_after=retry,
                         permanent=400 <= exc.code < 500 and exc.code not in (408, 429)) from exc
    except (urllib.error.URLError, TimeoutError, OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        raise FetchError(str(exc), permanent=isinstance(exc, (UnicodeError, json.JSONDecodeError, ValueError))) from exc


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise FetchError("Upstream redirect rejected", permanent=True)


class UpstreamClient:
    """Sequential caller with injectable I/O, waits, clock and cancellation."""

    def __init__(self, *, base: str = API_BASE, transport: Callable[[str, float, int], dict[str, Any]] = default_transport,
                 timeout: float = 10.0, delay: float = DEFAULT_DELAY_S, attempts: int = MAX_ATTEMPTS,
                 cancel: threading.Event | None = None, clock: Callable[[], float] = time.monotonic,
                 wait: Callable[[float], bool] | None = None, jitter: Callable[[], float] = random.random):
        parsed = urllib.parse.urlsplit(base)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("Upstream base must be an HTTPS origin")
        if timeout <= 0 or delay < 0 or not 1 <= attempts <= 5:
            raise ValueError("Invalid upstream request limits")
        self.base = base.rstrip("/")
        self.transport = transport
        self.timeout = timeout
        self.delay = delay
        self.attempts = attempts
        self.cancel = cancel or threading.Event()
        self.clock = clock
        self.wait = wait or self.cancel.wait
        self.jitter = jitter
        self._last_request: float | None = None

    def _pause(self, seconds: float) -> None:
        if self.cancel.is_set() or (seconds > 0 and self.wait(seconds)):
            raise FetchCancelled("Upstream request cancelled")

    def _get(self, path: str, limit: int = MAX_RESPONSE_BYTES) -> dict[str, Any]:
        last: FetchError | None = None
        for attempt in range(self.attempts):
            self._pause(max(0.0, self.delay - (self.clock() - self._last_request)) if self._last_request is not None else 0.0)
            self._last_request = self.clock()
            try:
                return self.transport(self.base + path, self.timeout, limit)
            except FetchError as exc:
                last = exc
                # Long rate limits belong in the caller's persistent cooldown,
                # not in a sleeping worker or an expiring interprocess claim.
                if exc.permanent or (exc.retry_after or 0) > 30 or attempt + 1 == self.attempts:
                    break
                self._pause(max(exc.retry_after or 0.0, self.delay * (2 ** attempt) * (1.0 + self.jitter())))
            except (TimeoutError, OSError) as exc:
                last = FetchError(str(exc))
                if attempt + 1 == self.attempts:
                    break
                self._pause(self.delay * (2 ** attempt) * (1.0 + self.jitter()))
        raise last or FetchError("Upstream unavailable")

    def index(self) -> dict[str, Any]:
        return validate_index(self._get("/api/index", MAX_INDEX_BYTES))

    def battle(self, battle_format: str, species_id: str, *, route: str | None = None) -> dict[str, Any]:
        if battle_format not in FORMATS:
            raise ValueError("Unsupported battle format")
        species_id = normalize_species_id(species_id)
        if not re.fullmatch(r"[a-z0-9]{1,64}", species_id):
            raise ValueError("Invalid species ID")
        route = route or species_id
        if not re.fullmatch(r"[A-Za-z0-9-]{1,80}", route):
            raise ValueError("Invalid indexed route")
        return validate_battle(self._get(f"/api/battle/{battle_format}/{route}"), battle_format, species_id)


_INDEX_KEYS = ("generatedAt", "dataVersion", "seasons", "defaultSeason")
_INDEX_ROW_KEYS = ("name", "battleName", "slug", "showdownId", "showdownName")
_DISPLAYED_STAT_FIELDS = ("hp", "attack", "defense", "sp_attack", "sp_defense", "speed")


def validate_index(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the index and keep only what the helper reads.

    The upstream index grew past 20 MB in season M9 (per-species page summaries
    plus a daily CSV list for every season). The helper needs identity fields,
    the non-daily (``Current``) sources and the displayed base stats, so the
    result is a few hundred kilobytes and fits the cache record limit.
    """
    rows = payload.get("pokemon")
    if not isinstance(rows, list) or not rows or len(rows) > 5000:
        raise ValueError("Invalid upstream index")
    compact_rows = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("name"), str):
            raise ValueError("Malformed index entry")
        sources = row.get("battleDataCsvs", [])
        if not isinstance(sources, list) or any(not isinstance(src, dict) or src.get("format") not in FORMATS or not isinstance(src.get("season"), str) for src in sources):
            raise ValueError("Malformed index sources")
        compact = {key: row[key] for key in _INDEX_ROW_KEYS if key in row}
        compact["battleDataCsvs"] = [
            {key: src[key] for key in ("season", "format", "path", "date") if key in src}
            for src in sources if not src.get("daily")
        ]
        summary = row.get("summary")
        primary = summary.get("primary") if isinstance(summary, dict) else None
        if isinstance(primary, dict):
            compact["summary"] = {"primary": {field: primary[field] for field in _DISPLAYED_STAT_FIELDS if field in primary}}
        compact_rows.append(compact)
    result = {key: payload[key] for key in _INDEX_KEYS if key in payload}
    result["pokemon"] = compact_rows
    return result


def _percent(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 100:
        raise ValueError("Invalid percentage")
    return float(value)


def _rank(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 10000:
        raise ValueError("Invalid rank")
    return value


def parse_battle_rows(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Normalize the API's flat category rows without changing coverage."""
    if not isinstance(rows, list) or len(rows) > 2000:
        raise ValueError("Invalid battle rows")
    result: dict[str, Any] = {key: [] for key in ("moves", "items", "abilities", "natures", "spreads", "teammates")}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Malformed battle row")
        bucket = _CATEGORIES.get(str(row.get("category") or "").strip().lower())
        if bucket is None:
            continue
        name = row.get("name")
        if bucket != "spreads" and (not isinstance(name, str) or not name.strip() or len(name) > 128):
            raise ValueError("Malformed row name")
        if bucket == "teammates":
            result[bucket].append(name.strip())
            continue
        percent = _percent(row.get("percentage_value"))
        rank = _rank(row.get("rank"))
        if bucket == "spreads":
            points = {}
            for field, stat in _POINT_FIELDS.items():
                value = row.get(field)
                if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 32:
                    raise ValueError("Malformed stat-point spread")
                points[stat] = value
            if sum(points.values()) > 66:
                raise ValueError("Illegal stat-point spread")
            result[bucket].append({"points": points, "percent": percent, "rank": rank})
        else:
            item = {"name": name.strip(), "percent": percent, "rank": rank}
            if bucket == "natures":
                item.update(raises=str(row.get("stat_up") or "").strip(), lowers=str(row.get("stat_down") or "").strip())
            result[bucket].append(item)
    return result


def validate_battle(payload: Mapping[str, Any], battle_format: str, species_id: str) -> dict[str, Any]:
    if not isinstance(payload, dict) or payload.get("format") != battle_format:
        raise ValueError("Upstream format mismatch")
    actual = normalize_species_id(payload.get("pokemon"), showdown_id=payload.get("showdownId"))
    if actual != species_id:
        raise ValueError("Upstream species mismatch")
    if not isinstance(payload.get("season"), str) or not isinstance(payload.get("source"), str):
        raise ValueError("Missing upstream provenance")
    if f"/{battle_format}/" not in "/" + payload["source"]:
        raise ValueError("Source path format mismatch")
    parse_battle_rows(payload.get("rows"))
    return dict(payload)


def normalize_battle(payload: Mapping[str, Any], index_entry: Mapping[str, Any], battle_format: str, species_id: str) -> dict[str, Any]:
    validate_battle(payload, battle_format, species_id)
    indexed = normalize_species_id(index_entry.get("name"), showdown_id=index_entry.get("showdownId"))
    if indexed != species_id:
        raise ValueError("Index species identity mismatch")
    summary = index_entry.get("summary") or {}
    primary = summary.get("primary") or {} if isinstance(summary, dict) else {}
    displayed = {"hp": "hp", "atk": "attack", "def": "defense", "spa": "sp_attack", "spd": "sp_defense", "spe": "speed"}
    stats = {stat: int(primary[field]) for stat, field in displayed.items()
             if isinstance(primary, dict) and isinstance(primary.get(field), (int, float)) and not isinstance(primary.get(field), bool) and math.isfinite(primary[field])}
    return {"name": str(payload.get("pokemon")), "showdown_id": species_id,
            "source_path": str(payload.get("source")), "displayed_base_stats": stats or None,
            **parse_battle_rows(payload["rows"])}
