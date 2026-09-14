"""Import a complete MetaVGC featured collection into the role-neutral MC corpus.

The MetaVGC page is rendered dynamically, so this importer consumes a captured
list of its structured team records. Exact Pokepaste exports are fetched through
a resumable local cache and augmented with the Champions stat-point spreads
shown by MetaVGC when the paste itself omits them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import ssl
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

import certifi
from poke_env.data import to_id_str
from poke_env.teambuilder import Teambuilder

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.doubles.teams.team_corpus import analyze_team_export
from config.settings import BATTLE_FORMAT

DEFAULT_SOURCE = ROOT / "tmp" / "metavgc_worlds_2026_all_teams.json"
DEFAULT_CAPTURE_REPORT = ROOT / "tmp" / "metavgc_worlds_2026_capture_report.json"
DEFAULT_CORPUS = ROOT / "teams" / "reg_mb_general"
DEFAULT_SHOWDOWN = ROOT.parent / "pokemon-showdown"
DEFAULT_RAW_CACHE = ROOT / "tmp" / "metavgc_worlds_2026_pokepaste_raw"
SOURCE_PAGE = "https://metavgc.com/teams/featured/worlds-2026"
FORMAT_ID = BATTLE_FORMAT
SOURCE_REGULATION = "pokemonchampions-regb"
FORM_HEADERS = {
    "Arcanine [Hisuian Form]": "Arcanine-Hisui",
    "Basculegion [Female]": "Basculegion-F",
    "Basculegion [Male]": "Basculegion-M",
    "Floette [Eternal Flower]": "Floette-Eternal",
    "Lycanroc [Dusk Form]": "Lycanroc-Dusk",
    "Lycanroc Dusk": "Lycanroc-Dusk",
    "Maushold [Family of Three]": "Maushold-Three",
    "Maushold [Family of Four]": "Maushold",
    "Ninetales [Alolan Form]": "Ninetales-Alola",
    "Rotom [Wash Rotom]": "Rotom-Wash",
    "Samurott [Hisuian Form]": "Samurott-Hisui",
    "Sinistcha [Masterpiece Form]": "Sinistcha-Masterpiece",
    "Sinistcha [Unremarkable Form]": "Sinistcha",
    "Typhlosion [Hisuian Form]": "Typhlosion-Hisui",
    "Zoroark [Hisuian Form]": "Zoroark-Hisui",
}
EV_LABELS = (
    ("hp", "HP"),
    ("atk", "Atk"),
    ("def", "Def"),
    ("spa", "SpA"),
    ("spd", "SpD"),
    ("spe", "Spe"),
)


def _slug(value: str) -> str:
    result = re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
    return result or "unknown"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fetch_text(url: str, *, timeout: float = 30.0) -> str:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "PokemonChampBot/1.0 team-corpus importer"},
    )
    # Python's Windows certificate-store loader is unreliable in some conda
    # environments; use the environment's pinned Mozilla CA bundle explicitly.
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(request, timeout=timeout, context=context) as response:
        return response.read().decode("utf-8").strip()


def _normalize_newlines(value: str) -> str:
    """Normalize both normal CRLF and Windows-written CRCRLF source text."""

    return value.replace("\r\r\n", "\n").replace("\r\n", "\n").replace("\r", "\n")


def _base_ability_name(meta_mon: dict[str, Any]) -> str:
    value = meta_mon.get("baseAbility")
    if isinstance(value, dict):
        value = value.get("name")
    return str(value or "").strip()


def _team_public_id(team: dict[str, Any]) -> str:
    public_id = str(team.get("publicId") or "").strip().strip("/")
    if public_id.startswith("teams/"):
        public_id = public_id.removeprefix("teams/")
    if not public_id:
        href = str(team.get("href") or "").strip().strip("/")
        public_id = href.removeprefix("teams/")
    if not public_id:
        raise ValueError(f"{team.get('id')}: missing MetaVGC public team ID")
    return public_id


def _team_record(team: dict[str, Any]) -> str:
    record = str(team.get("record") or "").strip()
    if record:
        return record
    match = re.match(r"^#([^\s]+)", str(team.get("title") or "").strip())
    return match.group(1) if match else "unknown"


def _cached_pokepaste(
    raw_url: str,
    *,
    cache_root: Path,
    public_id: str,
) -> tuple[str, bool]:
    cache_root.mkdir(parents=True, exist_ok=True)
    paste_id = raw_url.rstrip("/").split("/")[-2]
    cache_name = _slug(paste_id) or _slug(public_id)
    cache_path = cache_root / f"{cache_name}.txt"
    if cache_path.is_file():
        export = cache_path.read_bytes().decode("utf-8")
        return _normalize_newlines(export).strip(), True
    export = _normalize_newlines(_fetch_text(raw_url))
    cache_path.write_text(export.rstrip() + "\n", encoding="utf-8", newline="\n")
    return export, False


def _positive_evs(meta_mon: dict[str, Any]) -> str:
    evs = meta_mon.get("evs") or {}
    parts = [
        f"{int(evs.get(key, 0))} {label}"
        for key, label in EV_LABELS
        if int(evs.get(key, 0)) > 0
    ]
    if not parts:
        raise ValueError(f"Missing MetaVGC stat points for {meta_mon.get('name')}")
    return "EVs: " + " / ".join(parts)


def _blocks(export: str) -> list[str]:
    normalized = _normalize_newlines(export).strip()
    return [block.strip() for block in re.split(r"\n\s*\n", normalized) if block.strip()]


def _match_meta_member(
    parsed_mon: Any,
    meta_by_item: dict[str, dict[str, Any]],
    meta_members: list[dict[str, Any]],
    *,
    team_id: str,
) -> dict[str, Any]:
    item_id = to_id_str(parsed_mon.item or "")
    if item_id in meta_by_item:
        return meta_by_item[item_id]
    species_id = to_id_str(parsed_mon.species or parsed_mon.nickname)
    candidates = []
    for mon in meta_members:
        base_id = to_id_str(
            mon.get("original_base_id") or mon.get("name") or ""
        )
        pokemon_id = to_id_str(mon.get("pokemon_id") or mon.get("slug") or "")
        if (base_id and (species_id == base_id or species_id.startswith(base_id))) or (
            pokemon_id and species_id == pokemon_id
        ):
            candidates.append(mon)
    if len(candidates) != 1:
        raise ValueError(
            f"{team_id}: cannot match Pokepaste species {species_id} / item {item_id}"
        )
    return candidates[0]


def source_normalizations(export: str, team: dict[str, Any]) -> list[dict[str, str]]:
    """Describe source discrepancies repaired from MetaVGC's structured record."""

    meta_members = list(team.get("pokemon", []))
    meta_by_item = {
        to_id_str(mon.get("item") or ""): mon for mon in meta_members
    }
    corrections: list[dict[str, str]] = []
    for block in _blocks(export):
        parsed = Teambuilder.parse_showdown_team(block)
        if len(parsed) != 1:
            continue
        meta_mon = _match_meta_member(
            parsed[0], meta_by_item, meta_members, team_id=str(team.get("id"))
        )
        raw_item = str(parsed[0].item or "")
        meta_item = str(meta_mon.get("item") or "")
        if to_id_str(raw_item) != to_id_str(meta_item):
            corrections.append(
                {
                    "field": "item",
                    "pokemon": str(meta_mon.get("name") or parsed[0].nickname),
                    "pokepaste_value": raw_item,
                    "metavgc_value": meta_item,
                    "reason": "MetaVGC value is recognized by the pinned MB simulator",
                }
            )
        raw_header = block.splitlines()[0].rsplit("@", 1)[0].strip()
        canonical_header = FORM_HEADERS.get(raw_header, raw_header)
        if raw_header != canonical_header:
            corrections.append(
                {
                    "field": "species",
                    "pokemon": str(meta_mon.get("name") or raw_header),
                    "pokepaste_value": raw_header,
                    "metavgc_value": canonical_header,
                    "reason": "Normalized to the pinned Showdown species identifier",
                }
            )
        raw_ability = str(parsed[0].ability or "")
        base_ability = _base_ability_name(meta_mon)
        if base_ability and raw_ability != base_ability:
            corrections.append(
                {
                    "field": "ability",
                    "pokemon": str(meta_mon.get("name") or raw_header),
                    "pokepaste_value": raw_ability,
                    "metavgc_value": base_ability,
                    "reason": "Use the base-form ability before Mega Evolution",
                }
            )
        if any(line.strip() == "Tera Type:" for line in block.splitlines()):
            corrections.append(
                {
                    "field": "tera_type",
                    "pokemon": str(meta_mon.get("name") or raw_header),
                    "pokepaste_value": "",
                    "metavgc_value": "omitted",
                    "reason": "Removed an empty field that changes parser identity",
                }
            )
    return corrections


def enrich_pokepaste_export(export: str, team: dict[str, Any]) -> str:
    """Add Level 50 and MetaVGC stat points without changing paste choices."""

    blocks = _blocks(export)
    if len(blocks) != 6:
        raise ValueError(f"{team.get('id')}: Pokepaste contains {len(blocks)} sets")
    meta_members = list(team.get("pokemon", []))
    meta_by_item = {to_id_str(mon.get("item") or ""): mon for mon in meta_members}
    if len(meta_by_item) != 6 or "" in meta_by_item:
        raise ValueError(f"{team.get('id')}: source items are missing or duplicated")

    enriched: list[str] = []
    matched_items: set[str] = set()
    for block in blocks:
        parsed = Teambuilder.parse_showdown_team(block)
        if len(parsed) != 1:
            raise ValueError(f"{team.get('id')}: could not parse one Pokepaste set")
        meta_mon = _match_meta_member(
            parsed[0],
            meta_by_item,
            meta_members,
            team_id=str(team.get("id")),
        )
        matched_items.add(to_id_str(meta_mon.get("item") or ""))

        lines = [
            line.rstrip()
            for line in block.splitlines()
            if line.strip() and line.strip() != "Tera Type:"
        ]
        raw_item = str(parsed[0].item or "")
        meta_item = str(meta_mon.get("item") or "")
        raw_header = lines[0].rsplit("@", 1)[0].strip()
        canonical_header = FORM_HEADERS.get(raw_header, raw_header)
        lines[0] = f"{canonical_header} @ {meta_item}"
        if to_id_str(raw_item) != to_id_str(meta_item):
            lines[0] = f"{canonical_header} @ {meta_item}"
        base_ability = _base_ability_name(meta_mon)
        if base_ability:
            for index, line in enumerate(lines):
                if line.startswith("Ability:"):
                    lines[index] = f"Ability: {base_ability}"
                    break
        ability_index = next(
            (index for index, line in enumerate(lines) if line.startswith("Ability:")),
            0,
        )
        if not any(line.startswith("Level:") for line in lines):
            lines.insert(ability_index + 1, "Level: 50")
        if not any(line.startswith("EVs:") for line in lines):
            nature_index = next(
                (
                    index
                    for index, line in enumerate(lines)
                    if line.endswith(" Nature")
                ),
                len(lines),
            )
            lines.insert(nature_index, _positive_evs(meta_mon))
        enriched.append("\n".join(lines))

    if matched_items != set(meta_by_item):
        raise ValueError(f"{team.get('id')}: Pokepaste and MetaVGC members differ")
    result = "\n\n".join(enriched).strip() + "\n"
    if len(Teambuilder.parse_showdown_team(result)) != 6:
        raise ValueError(f"{team.get('id')}: enriched export is not a six-member team")
    return result


def _family_id(roster: tuple[str, ...]) -> str:
    digest = hashlib.sha256("|".join(roster).encode("utf-8")).hexdigest()[:10]
    return f"worlds26_roster_{digest}"


def assign_family_splits(
    family_sizes: dict[str, int],
    *,
    total_teams: int,
) -> dict[str, str]:
    """Assign whole roster families near a deterministic 2/3-1/6-1/6 target."""

    if sum(family_sizes.values()) != total_teams:
        raise ValueError("Family sizes do not sum to total_teams")
    targets = {
        "train": max(1, round(total_teams * 2 / 3)),
        "validation": max(1, round(total_teams / 6)),
    }
    targets["holdout"] = max(
        1, total_teams - targets["train"] - targets["validation"]
    )
    counts = {split: 0 for split in targets}
    result: dict[str, str] = {}
    families = sorted(
        family_sizes.items(),
        key=lambda row: (
            -row[1],
            hashlib.sha256(
                f"reg_mb_general_v1|{row[0]}".encode("utf-8")
            ).hexdigest(),
        ),
    )
    split_order = {"train": 0, "validation": 1, "holdout": 2}
    for family, size in families:
        split = min(
            targets,
            key=lambda candidate: (
                sum(
                    abs(
                        counts[name]
                        + (size if name == candidate else 0)
                        - targets[name]
                    )
                    for name in targets
                ),
                split_order[candidate],
            ),
        )
        result[family] = split
        counts[split] += size
    return result


def _showdown_report(
    manifest: Path,
    *,
    showdown_root: Path,
    report_path: Path,
) -> dict[str, Any]:
    command = [
        "node",
        str(ROOT / "scripts" / "validate_showdown_team_corpus.js"),
        "--manifest",
        str(manifest),
        "--showdown-root",
        str(showdown_root),
        "--format",
        FORMAT_ID,
    ]
    completed = subprocess.run(
        command,
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if completed.returncode not in {0, 2}:
        raise RuntimeError(completed.stderr.strip() or completed.stdout.strip())
    report = json.loads(completed.stdout)
    if not report.get("showdown_commit"):
        raise RuntimeError("Showdown validation did not report a pinned commit")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-json", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument(
        "--capture-report",
        type=Path,
        default=DEFAULT_CAPTURE_REPORT,
        help="Optional capture-provenance report to archive with the corpus",
    )
    parser.add_argument("--corpus-root", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--showdown-root", type=Path, default=DEFAULT_SHOWDOWN)
    parser.add_argument("--raw-cache", type=Path, default=DEFAULT_RAW_CACHE)
    parser.add_argument(
        "--expected-source-count",
        type=int,
        default=0,
        help="Optional exact cardinality gate; 0 accepts a nonempty deduplicated capture",
    )
    parser.add_argument("--request-delay", type=float, default=0.15)
    parser.add_argument(
        "--replace-source-import",
        action="store_true",
        help="Replace only a prior manifest consisting entirely of this source",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source_path = args.source_json.resolve()
    corpus_root = args.corpus_root.resolve()
    manifest_path = corpus_root / "manifest.json"
    source = json.loads(source_path.read_text(encoding="utf-8"))
    if not isinstance(source, list) or not source:
        raise ValueError("Source payload must contain at least one team")
    if any(team.get("regulation") != SOURCE_REGULATION for team in source):
        raise ValueError(f"Source contains a team outside {SOURCE_REGULATION}")
    if args.expected_source_count and len(source) != args.expected_source_count:
        raise ValueError(
            f"Expected {args.expected_source_count} source teams, got {len(source)}"
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    existing_entries = list(manifest.get("teams") or [])
    if existing_entries and not args.replace_source_import:
        raise ValueError("Destination manifest is not empty; refusing an implicit merge")
    if existing_entries:
        if any(
            entry.get("source", {}).get("collection") != SOURCE_PAGE
            for entry in existing_entries
        ):
            raise ValueError("Replacement is limited to the existing MetaVGC import")
        for entry in existing_entries:
            existing_path = (corpus_root / entry["file"]).resolve()
            if corpus_root not in existing_path.parents or not existing_path.is_file():
                raise ValueError(f"Unsafe or missing replacement target: {existing_path}")
            if _sha256(existing_path) != entry.get("sha256"):
                raise ValueError(f"Replacement target was modified: {existing_path}")

    generated: list[dict[str, Any]] = []
    exports: dict[str, str] = {}
    fingerprint_rows: dict[str, dict[str, Any]] = {}
    rejected: list[dict[str, Any]] = []
    exact_duplicate_count = 0
    cache_hits = 0
    for index, team in enumerate(source, start=1):
        paste_url = str(team.get("pokepaste") or "").rstrip("/")
        if not paste_url.startswith("https://pokepast.es/"):
            rejected.append(
                {
                    "source_index": index,
                    "metavgc_team_id": team.get("id"),
                    "public_id": _team_public_id(team),
                    "player": team.get("player"),
                    "stage": "source",
                    "reason": "missing trusted Pokepaste URL",
                }
            )
            continue
        raw_url = paste_url + "/raw"
        public_id = _team_public_id(team)
        raw_export, cache_hit = _cached_pokepaste(
            raw_url,
            cache_root=args.raw_cache.resolve(),
            public_id=public_id,
        )
        cache_hits += int(cache_hit)
        try:
            normalizations = source_normalizations(raw_export, team)
            export = enrich_pokepaste_export(raw_export, team)
        except ValueError as exc:
            rejected.append(
                {
                    "source_index": index,
                    "metavgc_team_id": team.get("id"),
                    "public_id": public_id,
                    "player": team.get("player"),
                    "pokepaste": paste_url,
                    "stage": "normalization",
                    "reason": str(exc),
                }
            )
            continue
        roster, fingerprint = analyze_team_export(
            export, team_id=f"metavgc_source_{index}"
        )
        duplicate = fingerprint_rows.get(fingerprint)
        source_variant = {
            "source_index": index,
            "metavgc_team_id": team.get("id"),
            "public_id": public_id,
            "player": team.get("player"),
            "record": _team_record(team),
            "pokepaste": paste_url,
        }
        if duplicate is not None:
            duplicate["duplicates"].append(source_variant)
            exact_duplicate_count += 1
            continue
        stable_suffix = hashlib.sha256(public_id.encode("utf-8")).hexdigest()[:10]
        team_id = (
            f"worlds26_{_slug(str(team.get('player') or 'unknown'))}_{stable_suffix}"
        )
        family_id = _family_id(roster)
        exports[team_id] = export
        row = {
            "team_id": team_id,
            "family_id": family_id,
            "source_index": index,
            "team": team,
            "public_id": public_id,
            "raw_url": raw_url,
            "normalizations": normalizations,
            "roster": roster,
            "duplicates": [],
        }
        generated.append(row)
        fingerprint_rows[fingerprint] = row
        if not cache_hit and args.request_delay > 0 and index < len(source):
            time.sleep(args.request_delay)

    family_sizes = Counter(row["family_id"] for row in generated)
    family_splits = assign_family_splits(dict(family_sizes), total_teams=len(generated))
    retrieved_at = date.today().isoformat()
    entries: list[dict[str, Any]] = []
    for row in generated:
        split = family_splits[row["family_id"]]
        relative = Path(split) / f"{row['team_id']}.txt"
        destination = corpus_root / relative
        if destination.exists() and not args.replace_source_import:
            raise FileExistsError(f"Refusing to overwrite {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(exports[row["team_id"]], encoding="utf-8")
        team = row["team"]
        record = _team_record(team)
        record_tag = "record_" + _slug(record)
        entries.append(
            {
                "team_id": row["team_id"],
                "family_id": row["family_id"],
                "split": split,
                "file": relative.as_posix(),
                "sha256": _sha256(destination),
                "mb_legality": "pending",
                "source": {
                    "name": "MetaVGC Worlds 2026 featured teams",
                    "reference": f"https://metavgc.com/teams/{row['public_id']}",
                    "collection": SOURCE_PAGE,
                    "pokepaste": team["pokepaste"],
                    "pokepaste_raw": row["raw_url"],
                    "metavgc_team_id": team.get("id") or row["public_id"],
                    "player": team.get("player") or "unknown",
                    "record": record,
                    "tournament": team.get("tournament") or "World Championships 2026",
                    "retrieved_at": retrieved_at,
                    "normalizations": row["normalizations"],
                    "duplicate_source_records": row["duplicates"],
                },
                "tags": ["worlds_2026", "official", record_tag],
            }
        )

    entries.sort(key=lambda entry: entry["team_id"])
    new_paths = {(corpus_root / entry["file"]).resolve() for entry in entries}
    for entry in existing_entries:
        old_path = (corpus_root / entry["file"]).resolve()
        if old_path not in new_paths and old_path.is_file():
            old_path.unlink()
    manifest["teams"] = entries
    manifest["imports"] = [
        {
            "source": SOURCE_PAGE,
            "source_sha256": _sha256(source_path),
            "retrieved_at": retrieved_at,
            "source_team_count": len(source),
            "unique_export_count": len(generated),
            "exact_duplicate_count": exact_duplicate_count,
            "source_rejected_count": len(rejected),
            "split_method": "family-grouped deterministic 2/3-1/6-1/6",
        }
    ]
    capture_report_path = args.capture_report.resolve()
    if capture_report_path.is_file():
        capture_report = json.loads(capture_report_path.read_text(encoding="utf-8"))
        manifest["imports"][0]["capture"] = capture_report
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    sources_dir = corpus_root / "sources"
    sources_dir.mkdir(parents=True, exist_ok=True)
    archived_source = sources_dir / "metavgc_worlds_2026_all_teams_v1.json"
    shutil.copyfile(source_path, archived_source)
    archived_capture_report = None
    if capture_report_path.is_file():
        archived_capture_report = (
            sources_dir / "metavgc_worlds_2026_capture_report_v1.json"
        )
        shutil.copyfile(capture_report_path, archived_capture_report)
    report_path = sources_dir / "metavgc_worlds_2026_showdown_validation_v1.json"
    showdown = _showdown_report(
        manifest_path,
        showdown_root=args.showdown_root.resolve(),
        report_path=report_path,
    )

    results_by_id = {row["team_id"]: row for row in showdown["results"]}
    verified_entries: list[dict[str, Any]] = []
    quarantine_root = corpus_root / "incoming" / "metavgc_worlds_2026_rejected"
    for entry in manifest["teams"]:
        result = results_by_id[entry["team_id"]]
        if result["passed"]:
            stale_quarantine = quarantine_root / Path(entry["file"]).name
            if stale_quarantine.is_file():
                stale_quarantine.unlink()
            verified_entries.append(entry)
            continue
        original_path = corpus_root / entry["file"]
        quarantine_path = quarantine_root / original_path.name
        quarantine_path.parent.mkdir(parents=True, exist_ok=True)
        original_path.replace(quarantine_path)
        rejected.append(
            {
                "team_id": entry["team_id"],
                "metavgc_team_id": entry["source"].get("metavgc_team_id"),
                "public_id": entry["source"].get("reference", "").rstrip("/").split("/")[-1],
                "player": entry["source"].get("player"),
                "pokepaste": entry["source"].get("pokepaste"),
                "stage": "showdown_validation",
                "reason": "; ".join(result["problems"]),
                "quarantined_file": quarantine_path.relative_to(corpus_root).as_posix(),
            }
        )
    manifest["teams"] = verified_entries
    manifest["imports"][0]["retained_verified_count"] = len(verified_entries)
    manifest["imports"][0]["total_rejected_count"] = len(rejected)

    for entry in manifest["teams"]:
        entry["mb_legality"] = "showdown_verified"
        entry["verification"] = {
            "format": FORMAT_ID,
            "showdown_commit": showdown["showdown_commit"],
            "report": report_path.relative_to(corpus_root).as_posix(),
        }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    rejected_path = sources_dir / "metavgc_worlds_2026_rejected_v1.json"
    rejected_path.write_text(json.dumps(rejected, indent=2) + "\n", encoding="utf-8")
    legacy_archive = sources_dir / "metavgc_worlds_2026_initial_teams_v1.json"
    if args.replace_source_import and legacy_archive.is_file():
        legacy_archive.unlink()

    summary = {
        "imported": len(verified_entries),
        "source_records": len(source),
        "exact_duplicate_records": exact_duplicate_count,
        "quarantined_or_rejected": len(rejected),
        "pokepaste_cache_hits": cache_hits,
        "families": len({entry["family_id"] for entry in verified_entries}),
        "split_counts": dict(
            sorted(Counter(e["split"] for e in verified_entries).items())
        ),
        "showdown_verified": len(verified_entries),
        "manifest": str(manifest_path),
        "source_archive": str(archived_source),
        "capture_report": (
            str(archived_capture_report) if archived_capture_report else None
        ),
        "rejected_report": str(rejected_path),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
