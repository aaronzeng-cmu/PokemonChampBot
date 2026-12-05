"""Small, opt-in export of parsed battle text and its machine interpretation."""
from __future__ import annotations

import gzip
import lzma
import json
from pathlib import Path
import re

from config.regulation import REGULATION
from src.cv_bridge.direct_battle_log import parse_direct_log_event, protocol_line
from src.cv_bridge.direct_text import plain_text

from .hosted import read_json
from .localization import LANGUAGES
from .recording_archive import recorded_events_path
from .version import __version__

MAX_LOG_BYTES = 512 * 1024 * 1024
MAX_ROWS = 500_000
MAX_ROW_BYTES = 1024 * 1024
MAX_MESSAGES = 256
MAX_TEXT_BYTES = 512
MAX_EXPANDED_BYTES = 64 * 1024
MAX_UPLOAD_BYTES = 8 * 1024

_ADDRESS = re.compile(r"0x[0-9a-fA-F]{8,16}\b")
_PERSON_KEY = re.compile(r"(?:player|trainer|account|user)[_\s-]*(?:name|id|tag)|(?:^|[_\s-])(?:name|nickname)(?:$|[_\s-])|display[_\s-]*name", re.I)
_EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
_IP = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_PATH = re.compile(r"(?<!\w)(?:[A-Za-z]:[\\/]|/(?:Users|home|tmp|var|etc)/)[^\s<>\"']+", re.I)
_URL = re.compile(r"https?://[^\s<>\"']+", re.I)
_TRAINER_PREFIX = re.compile(r"\b[^.!?\n]{1,80}?\s+(?=sent\s+out\b|withdrew\b)", re.I)
_CHINESE_TRAINER_PREFIX = re.compile(r"^[^！!。.?\n]{1,80}?(?=派出了|收回了)")
_JAPANESE_TRAINER_PREFIX = re.compile(
    r"^[^！!。.?？\n]{1,80}?(?="
    r"は\s*.+?を\s*(?:繰り出した|くりだした|引っ込めた|ひっこめた)(?:[！!。.]|$)"
    r"|との\s*(?:勝負|しょうぶ)に\s*(?:勝った|かった|負けた|まけた)(?:[！!。.]|$)"
    r"|は\s*(?:降参|こうさん)した(?:[！!。.]|$))"
)


class NoBattleMessages(ValueError):
    """A valid finished recording contains no parseable battle text to share."""


def _recorded_event(text: str) -> dict | None:
    """Read old excerpts independently of preferences; reject locale conflicts."""
    events = [event for language in LANGUAGES
              if (event := parse_direct_log_event(text, language=language)) is not None]
    return events[0] if events and all(event == events[0] for event in events) else None


def _rows(path: Path):
    total = 0
    opener = lzma.open if path.suffix == ".xz" else Path.open
    with opener(path, "rb") as stream:
        for index in range(MAX_ROWS + 1):
            line = stream.readline(MAX_ROW_BYTES + 1)
            if not line:
                break
            total += len(line)
            if len(line) > MAX_ROW_BYTES or total > MAX_LOG_BYTES or index == MAX_ROWS:
                raise ValueError("Recording exceeds export bounds")
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("Malformed recording row")
            yield row


def _person_key(key: str) -> bool:
    return key.casefold() not in {"species_name", "pokemon_name"} and bool(_PERSON_KEY.search(key))


def export_session(session: Path) -> bytes:
    """Return a gzip JSON v2 excerpt; full archives and diagnostics stay local."""
    session = Path(session)
    manifest = read_json(session / "manifest.json", 65536)
    summary = read_json(session / "summary.json", 65536)
    if manifest.get("compact_journal") is not True or type(summary.get("exit_code")) is not int:
        raise ValueError("Choose a finished compact recording; active/raw recordings cannot be uploaded")
    path = recorded_events_path(session)
    if path.stat().st_size > MAX_LOG_BYTES:
        raise ValueError("Recording exceeds the 512 MiB source limit")

    names: set[str] = set()

    def collect_names(value, depth=0):
        if depth > 24:
            return
        if isinstance(value, dict):
            for key, item in value.items():
                if isinstance(key, str) and _person_key(key) and isinstance(item, str) and 3 <= len(item) <= 128:
                    names.add(item.strip())
                    if len(names) > 128:
                        raise ValueError("Too many player identifiers to redact")
                else:
                    collect_names(item, depth + 1)
        elif isinstance(value, list):
            for item in value:
                collect_names(item, depth + 1)

    collect_names(manifest)
    # Names can be learned after their first subtitle, so collect them before
    # building the excerpt. This pass does not retain graph/diagnostic payloads.
    for row in _rows(path):
        collect_names(row.get("payload"))

    def redact_text(value: str) -> str:
        value = _TRAINER_PREFIX.sub("[player] ", value)
        value = _CHINESE_TRAINER_PREFIX.sub("[player]", value)
        value = _JAPANESE_TRAINER_PREFIX.sub("[player]", value)
        from src.cv_bridge.international_game_language import redact_international_trainers
        value = redact_international_trainers(value)
        for name in sorted(names, key=len, reverse=True):
            if name:
                value = re.sub(r"(?<!\w)" + re.escape(name) + r"(?!\w)", "[player]", value, flags=re.I)
        for pattern, replacement in ((_EMAIL, "[email]"), (_IP, "[ip]"),
                                     (_PATH, "[path]"), (_URL, "[url]"),
                                     (_ADDRESS, "[address]")):
            value = pattern.sub(replacement, value)
        return value

    messages: list[dict[str, str | None]] = []
    truncated = False
    finished = False
    last_key = None
    for row in _rows(path):
        finished = row.get("kind") == "finished"
        if row.get("kind") != "ui_text_candidate":
            continue
        payload = row.get("payload")
        if not isinstance(payload, dict) or payload.get("phase") == "initial":
            continue
        raw = payload.get("text")
        if not isinstance(raw, str):
            continue
        # The game sometimes wraps one subtitle over two visual lines. Keep it
        # as one message while removing line breaks forbidden by the upload
        # schema; parse and redact the same normalized text.
        text = re.sub(r"\s+", " ", plain_text(raw)).strip()
        # Recordings retain their original language even if the UI preference
        # changes later. Parsing the bounded excerpt must not depend on it.
        if not text or _recorded_event(text) is None:
            continue
        # Reparse only the redacted text so machine output never contains the
        # original subtitle's names, contact details, paths, or addresses.
        human = redact_text(text)
        if (not human or "\n" in human or "\r" in human
                or len(human.encode("utf-8")) > MAX_TEXT_BYTES):
            truncated = True
            continue
        key = (payload.get("object"), human)
        if key == last_key:
            continue
        last_key = key
        machine_event = _recorded_event(human)
        machine = protocol_line(machine_event) if machine_event is not None else None
        if machine is not None and ("\n" in machine or "\r" in machine
                                    or len(machine.encode("utf-8")) > MAX_TEXT_BYTES):
            machine = None
        if len(messages) == MAX_MESSAGES:
            truncated = True
            continue
        messages.append({"human": human, "machine": machine})

    if not finished:
        raise ValueError("Recording is not finished")
    if not messages:
        raise NoBattleMessages("Recording has no parseable battle text to share")

    recorded_format = manifest.get("format_id")
    envelope = {"schema_version": 2, "helper_version": __version__,
                "format_id": recorded_format if recorded_format in (REGULATION.singles_format,
                                                                      REGULATION.doubles_format) else None,
                "failed": summary.get("failed") is True,
                "redaction": "battle-text-redacted-v1",
                "representation": "paired-parsed-text-v1",
                "truncated": truncated, "messages": messages}
    while True:
        raw = json.dumps(envelope, ensure_ascii=False, allow_nan=False,
                         separators=(",", ":")).encode("utf-8")
        body = gzip.compress(raw, mtime=0)
        if len(raw) <= MAX_EXPANDED_BYTES and len(body) <= MAX_UPLOAD_BYTES:
            return body
        messages.pop()
        if not messages:
            raise NoBattleMessages("Battle text could not fit the upload limit")
        envelope["truncated"] = True
