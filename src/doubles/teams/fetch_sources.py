"""Download active-regulation Champions Showdown teams from VGCPastes."""

from __future__ import annotations

import csv
import io
import json
import re
import ssl
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from poke_env.teambuilder import Teambuilder

from config.regulation import REGULATION
from src.doubles.teams.champions_format import convert_export_to_champions

POKEPAST_ID_RE = re.compile(r"pokepast\.es/([A-Za-z0-9]+)")
TEAM_ID_RE = re.compile(r"^[A-Z]{2,3}(\d+)$", re.IGNORECASE)
USER_AGENT = "PokemonChampBot-TeamFetcher/1.0 (+local research)"

VGC_PASTES_SHEET_ID = "1axlwmzPA49rYkqXh7zHvAtSP-TKbM0ijGYBPRflLSWw"
VGC_PASTES_KNOWN_GIDS: dict[str, str] = {
    "MA": "791705272",
    "MB": "1458357160",
    "MC": "2001945654",
}
# None until VGCPastes adds a tab for the current regulation; then it is discovered at
# fetch time. Never fall back to another regulation's tab.
VGC_PASTES_CHAMPIONS_GID: str | None = VGC_PASTES_KNOWN_GIDS.get(REGULATION.code)


def vgcpastes_csv_url(gid: str) -> str:
    return f"https://docs.google.com/spreadsheets/d/{VGC_PASTES_SHEET_ID}/export?format=csv&gid={gid}"


def resolve_vgcpastes_gid() -> str:
    gid = VGC_PASTES_CHAMPIONS_GID or discover_vgcpastes_tab_gid()[0]
    if not gid:
        raise RuntimeError(
            f"VGCPastes has no 'Champions {REGULATION.display}' tab yet. For Regulation M-D use "
            "scripts/fetch_md_competitive_teams.py (MetaVGC, Limitless, Pokepaste)."
        )
    return gid


def discover_vgcpastes_tab_gid(regulation_code: str | None = None) -> tuple[str | None, list[dict[str, str]]]:
    """Dynamically inspect VGCPastes sheet tabs for Champions <regulation_code> (e.g. 'Champions M-D')."""
    code = (regulation_code or REGULATION.code).upper()
    dashed = f"{code[0]}-{code[1:]}" if len(code) >= 2 else code
    html = _http_get(f"https://docs.google.com/spreadsheets/d/{VGC_PASTES_SHEET_ID}/htmlview")
    tabs = [
        {"name": m.group(1), "gid": m.group(2)}
        for m in re.finditer(r'name:\s*"([^"]+)",\s*pageUrl:[^}]+?gid:\s*"(\d+)"', html)
    ]
    exact = next(
        (t["gid"] for t in tabs if t["name"].strip().lower() == f"champions {dashed}".lower()),
        None,
    )
    if exact:
        return exact, tabs
    fuzzy = next(
        (
            t["gid"]
            for t in tabs
            if re.search(rf"\b{re.escape(dashed)}\b", t["name"], re.IGNORECASE)
            and "featured" not in t["name"].lower()
        ),
        None,
    )
    return fuzzy, tabs

REPLICA_STATUS_YES = frozenset({"yes", "y", "\u2714"})


@dataclass
class FetchedTeam:
    paste_id: str
    source: str
    export: str
    team_id: str = ""
    description: str = ""


def _ssl_context() -> ssl.SSLContext | None:
    try:
        import certifi
    except ImportError:
        return None
    return ssl.create_default_context(cafile=certifi.where())


def _http_get(url: str, *, timeout: float = 60.0) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    kwargs: dict = {"timeout": timeout}
    context = _ssl_context()
    if context is not None:
        kwargs["context"] = context
    with urllib.request.urlopen(req, **kwargs) as resp:
        return resp.read().decode("utf-8", errors="ignore")


def pokepast_raw_url(paste_id: str) -> str:
    return f"https://pokepast.es/{paste_id}/raw"


def fetch_pokepast(paste_id: str) -> str:
    return normalize_showdown_export(_http_get(pokepast_raw_url(paste_id)))


def normalize_showdown_export(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def validate_showdown_export(text: str) -> str:
    text = normalize_showdown_export(text)
    text = convert_export_to_champions(text)
    mons = Teambuilder.parse_showdown_team(text)
    if len(mons) != 6:
        raise ValueError(f"expected 6 Pokémon, found {len(mons)}")
    return text.strip() + "\n"


def _replica_status_is_yes(value: str) -> bool:
    return value.strip().lower() in REPLICA_STATUS_YES


def _team_id_sort_key(team_id: str) -> int:
    match = TEAM_ID_RE.match(team_id.strip())
    return int(match.group(1)) if match else -1


@dataclass
class VGCPastesRow:
    team_id: str
    paste_id: str
    description: str
    evs: str
    replica_status: str


def parse_vgcpastes_csv(csv_text: str) -> list[VGCPastesRow]:
    rows = list(csv.reader(io.StringIO(csv_text)))
    header_idx = next(
        (i for i, row in enumerate(rows) if row and row[0].strip() == "Team ID"),
        None,
    )
    if header_idx is None:
        raise ValueError("VGCPastes CSV: could not find header row (Team ID)")

    header = rows[header_idx]
    col = {name.strip(): idx for idx, name in enumerate(header) if name.strip()}

    required = ("Pokepaste", "EVs", "Replica Status")
    for name in required:
        if name not in col:
            raise ValueError(f"VGCPastes CSV: missing column {name!r}")

    paste_col = col["Pokepaste"]
    evs_col = col["EVs"]
    replica_col = col["Replica Status"]
    desc_col = col.get("Team Description", 1)

    entries: list[VGCPastesRow] = []
    for row in rows[header_idx + 1 :]:
        if not row or not TEAM_ID_RE.match(row[0].strip()):
            continue
        team_id = row[0].strip()
        if paste_col >= len(row):
            continue
        match = POKEPAST_ID_RE.search(row[paste_col])
        if not match:
            continue
        evs = row[evs_col].strip() if evs_col < len(row) else ""
        replica = row[replica_col].strip() if replica_col < len(row) else ""
        if evs.lower() != "yes" or not _replica_status_is_yes(replica):
            continue
        description = row[desc_col].strip() if desc_col < len(row) else ""
        entries.append(
            VGCPastesRow(
                team_id=team_id,
                paste_id=match.group(1),
                description=description,
                evs=evs,
                replica_status=replica,
            )
        )

    entries.sort(key=lambda e: _team_id_sort_key(e.team_id), reverse=True)
    return entries


def discover_vgcpastes_newest(
    *,
    limit: int = 50,
    csv_cache: Path | None = None,
) -> list[VGCPastesRow]:
    entries = parse_vgcpastes_csv(_load_vgcpastes_csv(csv_cache))
    seen: set[str] = set()
    unique: list[VGCPastesRow] = []
    for entry in entries:
        if entry.paste_id in seen:
            continue
        seen.add(entry.paste_id)
        unique.append(entry)
        if len(unique) >= limit:
            break
    return unique


def paste_id_from_url(url: str) -> str | None:
    match = POKEPAST_ID_RE.search(url)
    return match.group(1) if match else None


def fetch_from_paste_ids(
    paste_ids: list[str],
    *,
    source: str,
    delay_s: float = 0.35,
    meta: list[tuple[str, str]] | None = None,
) -> tuple[list[FetchedTeam], list[str]]:
    teams: list[FetchedTeam] = []
    errors: list[str] = []
    meta = meta or [( "", "")] * len(paste_ids)
    for paste_id, (team_id, description) in zip(paste_ids, meta):
        try:
            raw = fetch_pokepast(paste_id)
            export = validate_showdown_export(raw)
            teams.append(
                FetchedTeam(
                    paste_id=paste_id,
                    source=source,
                    export=export,
                    team_id=team_id,
                    description=description,
                )
            )
        except Exception as exc:  # noqa: BLE001 — collect per-URL failures
            label = team_id or paste_id
            errors.append(f"{label}: {exc}")
        time.sleep(delay_s)
    return teams, errors


def dedupe_by_packed(teams: list[FetchedTeam]) -> list[FetchedTeam]:
    seen: set[str] = set()
    unique: list[FetchedTeam] = []
    for team in teams:
        packed = Teambuilder.join_team(Teambuilder.parse_showdown_team(team.export))
        if packed in seen:
            continue
        seen.add(packed)
        unique.append(team)
    return unique


def _save_teams(out_dir: Path, all_teams: list[FetchedTeam]) -> list[dict]:
    for old in out_dir.glob("*.txt"):
        old.unlink()

    saved = []
    for idx, team in enumerate(all_teams, start=1):
        label = team.team_id or team.paste_id[:8]
        safe_label = re.sub(r"[^\w\-]+", "_", label)
        name = f"{idx:03d}_{team.source}_{safe_label}.txt"
        path = out_dir / name
        path.write_text(team.export, encoding="utf-8")
        saved.append(
            {
                "file": name,
                "paste_id": team.paste_id,
                "source": team.source,
                "team_id": team.team_id,
                "description": team.description,
            }
        )
    return saved


def _load_vgcpastes_csv(csv_cache: Path | None) -> tuple[str, str | None]:
    """CSV text and the sheet tab it came from (unknown for an older cache file)."""
    if csv_cache is not None and csv_cache.is_file():
        return csv_cache.read_text(encoding="utf-8"), VGC_PASTES_CHAMPIONS_GID
    gid = resolve_vgcpastes_gid()
    csv_text = _http_get(vgcpastes_csv_url(gid))
    if csv_cache is not None:
        csv_cache.parent.mkdir(parents=True, exist_ok=True)
        csv_cache.write_text(csv_text, encoding="utf-8")
    return csv_text, gid


def fetch_opponent_teams_from_vgcpastes(
    *,
    out_dir: Path,
    target: int = 50,
    csv_cache: Path | None = None,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_text, gid = _load_vgcpastes_csv(csv_cache)
    all_matching = parse_vgcpastes_csv(csv_text)

    entries: list[VGCPastesRow] = []
    seen: set[str] = set()
    for entry in all_matching:
        if entry.paste_id in seen:
            continue
        seen.add(entry.paste_id)
        entries.append(entry)
        if len(entries) >= target:
            break

    paste_ids = [e.paste_id for e in entries]
    meta = [(e.team_id, e.description) for e in entries]
    all_teams, all_errors = fetch_from_paste_ids(
        paste_ids,
        source="vgcpastes",
        meta=meta,
    )
    all_teams = dedupe_by_packed(all_teams)

    if len(all_teams) < target:
        have = {t.paste_id for t in all_teams}
        for entry in all_matching:
            if entry.paste_id in have:
                continue
            batch, errors = fetch_from_paste_ids(
                [entry.paste_id],
                source="vgcpastes",
                meta=[(entry.team_id, entry.description)],
            )
            all_teams.extend(batch)
            all_errors.extend(errors)
            all_teams = dedupe_by_packed(all_teams)
            have = {t.paste_id for t in all_teams}
            if len(all_teams) >= target:
                break

    all_teams = all_teams[:target]
    saved = _save_teams(out_dir, all_teams)

    manifest = {
        "regulation": REGULATION.code,
        "target": target,
        "saved": len(saved),
        "filter": {
            "evs": "Yes",
            "replica_status": "Yes (checkmark)",
            "selection": "newest by Team ID (PC####)",
        },
        "discovered_rows_matching_filter": len(all_matching),
        "errors": all_errors,
        "sources": {
            "vgcpastes_sheet": vgcpastes_csv_url(gid) if gid else "",
            "sheet_page": (
                f"https://docs.google.com/spreadsheets/d/{VGC_PASTES_SHEET_ID}/edit#gid={gid}" if gid else ""
            ),
        },
        "teams": saved,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    return manifest


def fetch_opponent_teams(
    *,
    out_dir: Path,
    target: int = 50,
    csv_cache: Path | None = None,
) -> dict:
    return fetch_opponent_teams_from_vgcpastes(
        out_dir=out_dir,
        target=target,
        csv_cache=csv_cache,
    )
