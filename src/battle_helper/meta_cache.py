"""Persistent, bounded direct-upstream usage cache.

Records are independent so one failed species refresh cannot age or replace
another. The cache is user-owned; installed resources and old hosted snapshots
are never imported here.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import threading
import time
from typing import Any, Callable, Iterator, Mapping

from config.helper_paths import user_root
from config.regulation import REGULATION
from .providers.champions_battle_data import SCHEMA_VERSION as PROVIDER_SCHEMA, normalize_species_id
from .stats import STAT_IDS, champions_points_spread, validate_spread
from .upstream_data import API_BASE, FORMATS, MAX_RESPONSE_BYTES, normalize_battle, validate_index

CACHE_SCHEMA = 1
FRESH_SECONDS = 24 * 3600
RETENTION_SECONDS = 14 * 24 * 3600
NEGATIVE_SECONDS = 6 * 3600
MAX_CACHE_BYTES = 32 * 1024 * 1024
LOCK_TIMEOUT_SECONDS = 5.0
CLAIM_SECONDS = 120.0
_ID = re.compile(r"[a-z0-9]{1,64}\Z")
_local_lock = threading.RLock()


def _finite(value: Any) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Nonfinite cache value")
    if isinstance(value, dict):
        for child in value.values():
            _finite(child)
    elif isinstance(value, list):
        for child in value:
            _finite(child)


def _read(path: Path, limit: int = MAX_RESPONSE_BYTES) -> dict[str, Any]:
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("Cache record exceeds size limit")
    value = json.loads(raw, parse_constant=lambda value: (_ for _ in ()).throw(ValueError("Nonfinite JSON")))
    if not isinstance(value, dict):
        raise ValueError("Cache record must be an object")
    _finite(value)
    return value


def _atomic(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    if len(raw) > MAX_RESPONSE_BYTES:
        raise ValueError("Cache record exceeds size limit")
    fd, name = tempfile.mkstemp(prefix=".pending-", suffix=".json", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as output:
            output.write(raw)
            output.flush()
            os.fsync(output.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


@contextmanager
def _file_lock(path: Path, timeout: float = LOCK_TIMEOUT_SECONDS) -> Iterator[None]:
    """One stable lock file shared by processes; never delete it after unlock."""
    path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout
    with _local_lock, path.open("a+b") as handle:
        handle.seek(0)
        if handle.read(1) != b"\0":
            handle.seek(0)
            handle.write(b"\0")
            handle.flush()
        while True:
            try:
                handle.seek(0)
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except (OSError, BlockingIOError):
                if time.monotonic() >= deadline:
                    raise TimeoutError("Metadata cache is busy")
                time.sleep(0.05)
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _validate_entry(entry: Any, species_id: str) -> dict[str, Any]:
    if not isinstance(entry, dict) or entry.get("showdown_id") != species_id:
        raise ValueError("Cache species identity mismatch")
    if not isinstance(entry.get("name"), str) or not entry["name"].strip() or len(entry["name"]) > 128:
        raise ValueError("Invalid species name")
    if not isinstance(entry.get("source_path"), str) or len(entry["source_path"]) > 512:
        raise ValueError("Invalid source path")
    for key in ("moves", "items", "abilities", "natures", "spreads", "teammates"):
        rows = entry.get(key)
        if not isinstance(rows, list) or len(rows) > 2000:
            raise ValueError(f"Invalid {key} rows")
        for row in rows:
            if key == "teammates":
                if not isinstance(row, str) or not row.strip() or len(row) > 128:
                    raise ValueError("Invalid teammate")
                continue
            if not isinstance(row, dict):
                raise ValueError(f"Malformed {key} row")
            percent = row.get("percent")
            if isinstance(percent, bool) or not isinstance(percent, (int, float)) or not math.isfinite(percent) or not 0 <= percent <= 100:
                raise ValueError("Invalid row percentage")
            rank = row.get("rank", 0)
            if isinstance(rank, bool) or not isinstance(rank, int) or not 0 <= rank <= 10000:
                raise ValueError("Invalid row rank")
            if key == "spreads":
                points = row.get("points")
                if not isinstance(points, dict) or set(points) != set(STAT_IDS) or any(
                    isinstance(points[stat], bool) or not isinstance(points[stat], int) or not 0 <= points[stat] <= 32
                    for stat in STAT_IDS
                ):
                    raise ValueError("Malformed spread points")
                if not validate_spread(champions_points_spread(points)).legal:
                    raise ValueError("Illegal spread")
            elif not isinstance(row.get("name"), str) or not row["name"].strip() or len(row["name"]) > 128:
                raise ValueError("Invalid row name")
    displayed = entry.get("displayed_base_stats")
    if displayed is not None and (not isinstance(displayed, dict) or any(
        stat not in STAT_IDS or isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 1000
        for stat, value in displayed.items()
    )):
        raise ValueError("Invalid displayed stats")
    _finite(entry)
    return entry


@dataclass(frozen=True)
class CacheResult:
    status: str  # fresh, stale, missing, negative
    entry: Mapping[str, Any] | None = None
    retrieved_at: float | None = None
    source_timestamp: str = ""
    season: str = ""
    regulation_mapping: str = "unknown"


class MetaCache:
    def __init__(self, *, home: Path | None = None, now: Callable[[], float] = time.time,
                 freshness: float = FRESH_SECONDS, retention: float = RETENTION_SECONDS,
                 negative_ttl: float = NEGATIVE_SECONDS, max_bytes: int = MAX_CACHE_BYTES):
        if freshness <= 0 or retention < freshness or negative_ttl <= 0 or max_bytes < 65536:
            raise ValueError("Invalid metadata cache limits")
        self.home = Path(home) if home is not None else user_root()
        self.root = self.home / "cache" / "championsbattledata.com" / f"schema-{CACHE_SCHEMA}" / REGULATION.slug
        self.lock_path = self.home / "cache" / "championsbattledata.com" / ".lock"
        self.now = now
        self.freshness = freshness
        self.retention = retention
        self.negative_ttl = negative_ttl
        self.max_bytes = max_bytes

    def _path(self, battle_format: str, species_id: str) -> Path:
        if battle_format not in FORMATS:
            raise ValueError("Unsupported battle format")
        species_id = normalize_species_id(species_id)
        if not _ID.fullmatch(species_id):
            raise ValueError("Invalid species ID")
        return self.root / battle_format / f"{species_id}.json"

    @property
    def index_path(self) -> Path:
        return self.root / "index.json"

    def _validate_record(self, value: dict[str, Any], battle_format: str, species_id: str) -> dict[str, Any]:
        if value.get("cache_schema") != CACHE_SCHEMA or value.get("upstream") != API_BASE or value.get("regulation") != REGULATION.code or value.get("format") != battle_format or value.get("species_id") != species_id:
            raise ValueError("Cache identity mismatch")
        if value.get("kind") not in ("entry", "negative"):
            raise ValueError("Invalid cache kind")
        for field in ("retrieved_at", "last_used_at"):
            stamp = value.get(field)
            if isinstance(stamp, bool) or not isinstance(stamp, (int, float)) or not math.isfinite(stamp) or stamp < 0:
                raise ValueError("Invalid cache timestamp")
        if value["kind"] == "entry":
            if not isinstance(value.get("season"), str) or not isinstance(value.get("source_timestamp"), str) or not isinstance(value.get("data_version"), str):
                raise ValueError("Invalid source provenance")
            mapping = value.get("regulation_mapping")
            if mapping not in ("unknown", f"confirmed:{REGULATION.code}"):
                raise ValueError("Invalid regulation mapping")
            _validate_entry(value.get("entry"), species_id)
            if f"/{battle_format}/" not in "/" + value["entry"]["source_path"]:
                raise ValueError("Cached source format mismatch")
        else:
            expiry = value.get("negative_until")
            if isinstance(expiry, bool) or not isinstance(expiry, (int, float)) or not math.isfinite(expiry) or expiry > value["retrieved_at"] + 24 * 3600:
                raise ValueError("Invalid negative expiry")
        return value

    def get(self, battle_format: str, species_id: str, *, touch: bool = True) -> CacheResult:
        path = self._path(battle_format, species_id)
        try:
            value = self._validate_record(_read(path), battle_format, normalize_species_id(species_id))
        except (OSError, ValueError, TypeError, KeyError, OverflowError):
            return CacheResult("missing")
        now = self.now()
        if value["retrieved_at"] > now + 300:
            return CacheResult("missing")
        if value["kind"] == "negative":
            return CacheResult("negative" if now < value["negative_until"] else "missing")
        age = max(0.0, now - value["retrieved_at"])
        if age > self.retention:
            return CacheResult("missing")
        if touch and now - value["last_used_at"] > 3600:
            try:
                with _file_lock(self.lock_path):
                    latest = self._validate_record(_read(path), battle_format, normalize_species_id(species_id))
                    latest["last_used_at"] = now
                    _atomic(path, latest)
            except (OSError, ValueError, TimeoutError):
                pass
        return CacheResult("fresh" if age <= self.freshness else "stale", value["entry"],
                           value["retrieved_at"], value["source_timestamp"], value["season"], value["regulation_mapping"])

    def put(self, battle_format: str, species_id: str, payload: Mapping[str, Any], index_entry: Mapping[str, Any],
            *, source_timestamp: str = "", data_version: str = "", regulation_confirmed: str | None = None) -> None:
        path = self._path(battle_format, species_id)
        species_id = normalize_species_id(species_id)
        if regulation_confirmed not in (None, REGULATION.code):
            raise ValueError("Wrong regulation mapping")
        entry = normalize_battle(payload, index_entry, battle_format, species_id)
        _validate_entry(entry, species_id)
        now = self.now()
        value = {"cache_schema": CACHE_SCHEMA, "kind": "entry", "upstream": API_BASE,
                 "regulation": REGULATION.code, "format": battle_format, "species_id": species_id,
                 "retrieved_at": now, "last_used_at": now, "source_timestamp": str(source_timestamp),
                 "data_version": str(data_version), "season": str(payload["season"]),
                 "regulation_mapping": f"confirmed:{REGULATION.code}" if regulation_confirmed else "unknown",
                 "entry": entry}
        if len(value["source_timestamp"]) > 128 or len(value["data_version"]) > 128 or len(value["season"]) > 64:
            raise ValueError("Upstream provenance exceeds limit")
        self._validate_record(value, battle_format, species_id)
        with _file_lock(self.lock_path):
            _atomic(path, value)
            self._prune_locked()

    def put_negative(self, battle_format: str, species_id: str, reason: str) -> None:
        path = self._path(battle_format, species_id)
        if reason not in ("not_in_index", "not_in_format", "HTTP 404"):
            raise ValueError("Only known unsupported species can be negative-cached")
        # A transient negative must not replace a previously valid record.
        if self.get(battle_format, species_id, touch=False).entry is not None:
            return
        now = self.now()
        value = {"cache_schema": CACHE_SCHEMA, "kind": "negative", "upstream": API_BASE,
                 "regulation": REGULATION.code, "format": battle_format,
                 "species_id": normalize_species_id(species_id), "retrieved_at": now,
                 "last_used_at": now, "negative_until": now + self.negative_ttl, "reason": reason}
        with _file_lock(self.lock_path):
            if self.get(battle_format, species_id, touch=False).entry is None:
                _atomic(path, value)

    def put_index(self, payload: Mapping[str, Any]) -> None:
        validated = validate_index(payload)
        _finite(validated)
        now = self.now()
        value = {"cache_schema": CACHE_SCHEMA, "upstream": API_BASE, "regulation": REGULATION.code,
                 "retrieved_at": now, "last_used_at": now, "index": validated}
        with _file_lock(self.lock_path):
            _atomic(self.index_path, value)
            self._prune_locked()

    def get_index(self) -> tuple[str, dict[str, Any] | None]:
        try:
            value = _read(self.index_path)
            if value.get("cache_schema") != CACHE_SCHEMA or value.get("upstream") != API_BASE or value.get("regulation") != REGULATION.code:
                raise ValueError("Index identity mismatch")
            payload = validate_index(value["index"])
            _finite(payload)
            age = self.now() - float(value["retrieved_at"])
            if not math.isfinite(age) or age < -300 or age > self.retention:
                return "missing", None
            if self.now() - float(value.get("last_used_at", 0)) > 3600:
                try:
                    with _file_lock(self.lock_path):
                        latest = _read(self.index_path)
                        latest["last_used_at"] = self.now()
                        _atomic(self.index_path, latest)
                except (OSError, ValueError, TimeoutError):
                    pass
            return ("fresh" if age <= self.freshness else "stale"), payload
        except (OSError, ValueError, TypeError, KeyError, OverflowError):
            return "missing", None

    def _state(self) -> dict[str, Any]:
        try:
            state = _read(self.root / "state.json", 1024 * 1024)
            if state.get("cache_schema") == CACHE_SCHEMA and state.get("regulation") == REGULATION.code and all(
                isinstance(state.get(key), dict) and all(
                    isinstance(name, str) and isinstance(stamp, (int, float)) and not isinstance(stamp, bool) and math.isfinite(stamp)
                    for name, stamp in state[key].items()
                ) for key in ("cooldowns", "claims", "relevant")
            ):
                return state
        except (OSError, ValueError):
            pass
        return {"cache_schema": CACHE_SCHEMA, "regulation": REGULATION.code, "cooldowns": {}, "claims": {}, "relevant": {}}

    def remember(self, battle_format: str, species_id: str) -> None:
        self._path(battle_format, species_id)
        key = f"{battle_format}/{normalize_species_id(species_id)}"
        with _file_lock(self.lock_path):
            state = self._state()
            state["relevant"][key] = self.now()
            self._save_state(state)

    def relevant(self, battle_format: str, *, limit: int = 100) -> list[str]:
        if battle_format not in FORMATS:
            raise ValueError("Unsupported battle format")
        rows = [(key.split("/", 1)[1], stamp) for key, stamp in self._state()["relevant"].items()
                if key.startswith(battle_format + "/") and isinstance(stamp, (int, float))]
        return [name for name, _ in sorted(rows, key=lambda item: item[1], reverse=True)[:limit]]

    def cached_species(self, battle_format: str) -> list[str]:
        """Safe filenames only; records are validated by ``get`` before use."""
        if battle_format not in FORMATS:
            raise ValueError("Unsupported battle format")
        folder = self.root / battle_format
        return sorted(path.stem for path in folder.glob("*.json") if _ID.fullmatch(path.stem))

    def summary(self, battle_format: str) -> dict[str, Any]:
        """Small read-only status for the desktop Data and sharing dialog."""
        if battle_format not in FORMATS:
            raise ValueError("Unsupported battle format")
        statuses = {"fresh": 0, "stale": 0, "negative": 0, "missing": 0}
        retrievals: list[float] = []
        sources: set[str] = set()
        unknown_mappings = 0
        for species_id in self.cached_species(battle_format):
            result = self.get(battle_format, species_id, touch=False)
            statuses[result.status] += 1
            if result.entry is not None:
                if result.retrieved_at is not None:
                    retrievals.append(result.retrieved_at)
                if result.source_timestamp:
                    sources.add(result.source_timestamp)
                if result.regulation_mapping == "unknown":
                    unknown_mappings += 1
        index_status, index = self.get_index()
        available = None
        if index is not None:
            available = sum(1 for row in index["pokemon"] if any(
                source.get("season") == "Current" and source.get("format") == battle_format
                for source in row.get("battleDataCsvs", ())
            ))
        return {"format": battle_format, "counts": statuses, "available": available,
                "index_status": index_status, "oldest_retrieved_at": min(retrievals) if retrievals else None,
                "newest_retrieved_at": max(retrievals) if retrievals else None,
                "source_timestamps": sorted(sources), "unknown_regulation_mappings": unknown_mappings}

    def cooldown_until(self, battle_format: str, species_id: str) -> float:
        self._path(battle_format, species_id)
        return float(self._state()["cooldowns"].get(f"{battle_format}/{normalize_species_id(species_id)}", 0))

    def set_cooldown(self, battle_format: str, species_id: str, until: float) -> None:
        self._path(battle_format, species_id)
        if not math.isfinite(until):
            raise ValueError("Invalid cooldown")
        key = f"{battle_format}/{normalize_species_id(species_id)}"
        with _file_lock(self.lock_path):
            state = self._state()
            state["cooldowns"][key] = until
            self._save_state(state)

    def claim(self, battle_format: str, species_id: str, *, lease: float = CLAIM_SECONDS) -> bool:
        self._path(battle_format, species_id)
        return self._claim_key(f"{battle_format}/{normalize_species_id(species_id)}", lease)

    def claim_index(self, *, lease: float = CLAIM_SECONDS) -> bool:
        return self._claim_key("index", lease)

    def _claim_key(self, key: str, lease: float) -> bool:
        if not math.isfinite(lease) or not 0 < lease <= 3600:
            raise ValueError("Invalid claim lease")
        with _file_lock(self.lock_path):
            state = self._state()
            now = self.now()
            if state["cooldowns"].get(key, 0) > now or state["claims"].get(key, 0) > now:
                return False
            state["claims"][key] = now + lease
            self._save_state(state)
            return True

    def release(self, battle_format: str, species_id: str) -> None:
        self._path(battle_format, species_id)
        self._release_key(f"{battle_format}/{normalize_species_id(species_id)}")

    def release_index(self) -> None:
        self._release_key("index")

    def _release_key(self, key: str) -> None:
        with _file_lock(self.lock_path):
            state = self._state()
            state["claims"].pop(key, None)
            self._save_state(state)

    def index_cooldown_until(self) -> float:
        return float(self._state()["cooldowns"].get("index", 0))

    def set_index_cooldown(self, until: float) -> None:
        if not math.isfinite(until):
            raise ValueError("Invalid cooldown")
        with _file_lock(self.lock_path):
            state = self._state()
            state["cooldowns"]["index"] = until
            self._save_state(state)

    def _save_state(self, state: dict[str, Any]) -> None:
        now = self.now()
        for key in ("cooldowns", "claims", "relevant"):
            state[key] = {name: stamp for name, stamp in state[key].items()
                          if isinstance(stamp, (int, float)) and math.isfinite(stamp)
                          and stamp > now - self.retention}
            if len(state[key]) > 1000:
                state[key] = dict(sorted(state[key].items(), key=lambda item: item[1], reverse=True)[:1000])
        _atomic(self.root / "state.json", state)

    def prune(self) -> None:
        with _file_lock(self.lock_path):
            self._prune_locked()

    def _prune_locked(self) -> None:
        now = self.now()
        # Only files beneath this cache's private upstream root are candidates.
        upstream_root = self.lock_path.parent
        for schema_dir in upstream_root.glob("schema-*"):
            if not schema_dir.is_dir():
                continue
            for reg_dir in schema_dir.iterdir():
                if not reg_dir.is_dir() or (schema_dir == self.root.parent and reg_dir == self.root):
                    continue
                if reg_dir.resolve().is_relative_to(upstream_root.resolve()) and reg_dir.resolve() != upstream_root.resolve():
                    shutil.rmtree(reg_dir)
            if schema_dir != self.root.parent:
                try:
                    schema_dir.rmdir()
                except OSError:
                    pass
        candidates: list[tuple[float, Path, int]] = []
        total = 0
        for path in self.root.rglob("*.json"):
            try:
                size = path.stat().st_size
                if path.name == "state.json":
                    total += size
                    continue
                value = _read(path)
                retrieved = float(value["retrieved_at"])
                last_used = float(value.get("last_used_at", retrieved))
                expiry = float(value.get("negative_until", retrieved + self.retention))
                if not math.isfinite(retrieved) or not math.isfinite(last_used) or now > min(retrieved + self.retention, expiry):
                    path.unlink(missing_ok=True)
                    continue
                total += size
                candidates.append((last_used, path, size))
            except (OSError, ValueError, KeyError, TypeError, OverflowError):
                path.unlink(missing_ok=True)
        for _, path, size in sorted(candidates):
            if total <= self.max_bytes:
                break
            path.unlink(missing_ok=True)
            total -= size


def provider_payload(cache: MetaCache, battle_format: str, species_ids: list[str]) -> dict[str, Any]:
    """Build a detached provider input from currently valid per-species entries."""
    if battle_format not in FORMATS:
        raise ValueError("Unsupported battle format")
    species = {}
    ages = []
    seasons = set()
    mappings = set()
    for species_id in dict.fromkeys(species_ids):
        result = cache.get(battle_format, species_id, touch=False)
        if result.entry is not None:
            species[normalize_species_id(species_id)] = dict(result.entry)
            ages.append(result.retrieved_at)
            seasons.add(result.season)
            mappings.add(result.regulation_mapping)
    return {"schema_version": PROVIDER_SCHEMA,
            "provenance": {"source": "championsbattledata.com", "api_base": API_BASE,
                           "format": battle_format, "season": next(iter(seasons)) if len(seasons) == 1 else "mixed",
                           "fetched_at": datetime.fromtimestamp(min(ages), timezone.utc).isoformat() if ages else "",
                           "regulation_confirmed": REGULATION.code if mappings == {f"confirmed:{REGULATION.code}"} else None,
                           "population": "in-game Champions ranked battles"},
            "species": species, "problems": []}
