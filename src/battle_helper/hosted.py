"""Optional hosted compatibility and opt-in log transport. No network at import time."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path
import tempfile
import time
import uuid
from urllib.parse import urlsplit
from urllib.request import Request, build_opener, HTTPRedirectHandler, HTTPSHandler

from config.helper_paths import resource_root, user_root
from config.regulation import REGULATION
from .version import __version__
from .upstream_data import ssl_context

MAX_META_BYTES = 8 * 1024 * 1024
MAX_BUG_REPORT_CHARS = 4000


def _reject_nonfinite(value):
    raise ValueError(f"Nonfinite JSON value: {value}")


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".pending-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def read_json(path: Path, limit: int = MAX_META_BYTES) -> dict:
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("Data exceeds the size limit")
    value = json.loads(raw, parse_constant=_reject_nonfinite)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError("Server redirects are not accepted")


def request_json(url: str, *, data: bytes | None = None, headers: dict | None = None, limit: int = MAX_META_BYTES) -> dict:
    """Bounded HTTPS only; uploads never follow redirects to another recipient."""
    validate_server(url)
    request = Request(url, data=data, headers={"User-Agent": f"PokemonChampHelper/{__version__}", **(headers or {})})
    deadline = time.monotonic() + 10
    chunks, total = [], 0
    with build_opener(_NoRedirect(), HTTPSHandler(context=ssl_context())).open(request, timeout=5) as response:
        if response.status != 200:
            raise ValueError(f"Server returned HTTP {response.status}")
        read = getattr(response, "read1", response.read)
        while True:
            chunk = read(min(65536, limit + 1 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
            if total > limit or time.monotonic() > deadline:
                raise ValueError("Server response exceeded its size or time limit")
    payload = json.loads(b"".join(chunks), parse_constant=_reject_nonfinite)
    if not isinstance(payload, dict):
        raise ValueError("Server response must be a JSON object")
    return payload


def validate_server(url: str) -> str:
    url = url.strip().rstrip("/")
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("Configure an HTTPS server URL without credentials, query, or fragment")
    return url


def configured_server() -> str:
    override = os.environ.get("BATTLE_HELPER_SERVER_URL")
    if override is not None:
        return validate_server(override) if override else ""
    try:
        value = read_json(resource_root() / "helper-server.json", 16384).get("base_url", "")
        return validate_server(value) if value else ""
    except FileNotFoundError:
        return ""


def validate_meta(payload: dict) -> dict:
    """Validate the complete envelope before making it visible to providers."""
    if type(payload.get("schema_version")) is not int or payload["schema_version"] != 1 or payload.get("format_id") != REGULATION.doubles_format:
        raise ValueError("Metadata schema or regulation does not match this helper")
    revision = payload.get("revision")
    if not isinstance(revision, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:+-]{0,127}", revision):
        raise ValueError("Missing metadata revision")
    data = payload.get("battle_data")
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ValueError("Invalid battle-data schema")
    species = data.get("species")
    if not isinstance(species, dict) or not species or len(species) > 3000:
        raise ValueError("Invalid species collection")
    if any(not isinstance(v, dict) for v in species.values()):
        raise ValueError("Invalid species entry")
    provenance = data.get("provenance")
    if not isinstance(provenance, dict) or provenance.get("format") != "Doubles":
        raise ValueError("Metadata must describe doubles")
    confirmed = provenance.get("regulation_confirmed")
    if confirmed and confirmed != REGULATION.code:
        raise ValueError("Metadata declares a different regulation")
    # Reject nonfinite values and malformed nested provider structures as well.
    json.dumps(payload, allow_nan=False)
    from .providers.champions_battle_data import ChampionsBattleDataProvider
    provider = ChampionsBattleDataProvider(data)
    if not provider.species_count:
        raise ValueError("Metadata contains no usable species")
    return payload


class HostedServices:
    def __init__(self, *, home: Path | None = None, server: str | None = None, transport=request_json):
        self.home = Path(home) if home is not None else user_root()
        self.server = configured_server() if server is None else (validate_server(server) if server else "")
        self.transport = transport
        self.cache = self.home / "cache" / f"hosted-meta-{REGULATION.slug}.json"
        self.preferences = self.home / "sharing.json"
        self._revoked = False

    def cached_meta(self) -> dict | None:
        try:
            return validate_meta(read_json(self.cache))
        except (OSError, ValueError, TypeError, AttributeError, KeyError, OverflowError):
            return None

    def refresh_meta(self) -> str:
        if not self.server:
            return "Metadata: bundled/cached data (server not configured)"
        try:
            payload = validate_meta(self.transport(f"{self.server}/v1/meta/{REGULATION.slug}.json"))
            atomic_json(self.cache, payload)
            return f"Metadata updated: {payload['revision']}"
        except Exception:
            # Keep the last validated cache untouched. Details from arbitrary
            # server responses must not be exposed as paths or rich UI text.
            fallback = "cached" if self.cached_meta() else "bundled"
            return f"Metadata update unavailable; using {fallback} data"

    def upload_allowed(self) -> bool:
        if self._revoked:
            return False
        try:
            prefs = read_json(self.preferences, 16384)
            return (bool(self.server) and prefs.get("allow_upload") is True and
                    prefs.get("server") == self.server and prefs.get("mode") == "automatic" and
                    type(prefs.get("enabled_at")) in (int, float) and
                    math.isfinite(prefs["enabled_at"]) and prefs["enabled_at"] > 0)
        except (OSError, ValueError):
            return False

    def auto_enabled_at(self) -> float | None:
        if not self.upload_allowed():
            return None
        try:
            return float(read_json(self.preferences, 16384)["enabled_at"])
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def set_upload_allowed(self, enabled: bool) -> None:
        if not enabled:
            # Revocation is immediate even if the disk is full/read-only.
            self._revoked = True
        if enabled and not self.server:
            raise ValueError("The log server has not been configured yet")
        started = time.time()
        if enabled and self.upload_allowed():
            started = self.auto_enabled_at() or started
        atomic_json(self.preferences, {"schema_version": 1, "allow_upload": bool(enabled),
                                       "server": self.server, "mode": "automatic",
                                       "enabled_at": started if enabled else None})
        self._revoked = not enabled

    def upload_session(self, session: Path) -> str:
        if not self.upload_allowed():
            raise PermissionError("Battle-log sharing is off")
        from .log_sharing import export_session
        body = export_session(session)
        # Recheck after preparation so disabling sharing cancels an unsent log.
        if not self.upload_allowed():
            raise PermissionError("Battle-log sharing was disabled")
        digest = hashlib.sha256(body).hexdigest()
        response = self.transport(
            f"{self.server}/v1/battle-logs", data=body,
            headers={"Content-Type": "application/json", "Content-Encoding": "gzip", "Idempotency-Key": digest},
            limit=65536,
        )
        receipt = response.get("receipt_id")
        if response.get("schema_version") != 1 or not isinstance(receipt, str) or not receipt or len(receipt) > 128:
            raise ValueError("The server did not acknowledge the upload")
        return receipt

    def send_bug_report(self, message: str) -> str:
        """Send only user-entered text after an explicit UI action."""
        if not self.server:
            raise ValueError("The bug-report server has not been configured yet")
        if not isinstance(message, str) or not 10 <= len(message.strip()) <= MAX_BUG_REPORT_CHARS:
            raise ValueError("Describe the bug in 10 to 4000 characters")
        payload = {"schema_version": 1, "report_id": uuid.uuid4().hex,
                   "helper_version": __version__, "message": message.strip()}
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        response = self.transport(
            f"{self.server}/v1/bug-reports", data=body,
            headers={"Content-Type": "application/json", "Idempotency-Key": hashlib.sha256(body).hexdigest()},
            limit=65536,
        )
        receipt = response.get("receipt_id")
        if response.get("schema_version") != 1 or not isinstance(receipt, str) or not receipt or len(receipt) > 128:
            raise ValueError("The server did not acknowledge the bug report")
        return receipt
