"""Fetch, normalize, and Showdown-validate live Regulation M-D competitive teams.

Discovers live Regulation M-D teams across:
  1. MetaVGC (https://metavgc.com/teams?regulation=reg-md + reg-md tournament pages)
  2. Limitless VGC API (https://play.limitlesstcg.com/api/tournaments?game=VGC)
  3. VGCPastes Google Sheet (dynamic tab discovery for 'Champions M-D')
  4. Seeded / CLI-supplied verified Reg M-D Pokepastes

Every candidate team is strictly validated against the pinned Showdown fa76963
`TeamValidator('gen9championsvgc2026regmd')`. Valid unique teams are exported to:
  - teams/reg_md_competitive/*.txt
  - data/reg_md/md_competitive_teams.json
  - data/reg_md/md_train_roster_v1.json (921 carryover M-C + dev-disjoint real M-D)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import certifi

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.doubles.teams.champions_format import convert_export_to_champions  # noqa: E402

USER_AGENT = "PokemonChampBot-MD-Fetcher/1.0 (+research)"
FORMAT_ID = "gen9championsvgc2026regmd"
SHOWDOWN_ROOT = None  # default: pinned engine from data/<reg>/showdown_*_manifest.json
DEX_JSON = ROOT / "data/reg_md/showdown_dex_fa76963.json"
DEV_POOL_JSON = ROOT / "data/reg_md/md_dev_pool_v1.json"
CARRYOVER_ROSTER_JSON = ROOT / "data/reg_mc/mc_train_roster_921.json"
VGC_PASTES_SHEET_ID = "1axlwmzPA49rYkqXh7zHvAtSP-TKbM0ijGYBPRflLSWw"

# Verified community Regulation M-D Pokepastes (all real published spreads)
SEEDED_MD_PASTES: tuple[tuple[str, str], ...] = (
    ("46c82c003fd7cbf0", "Community Reg M-D Pokepaste (Standard 222 Dondozo)"),
    ("63f94c57dcdc5a03", "Community Reg M-D Pokepaste (Mirror Herb Trick Room)"),
    ("b0da5c7051d111c0", "Community Reg M-D Pokepaste (Weakness Policy Armarouge)"),
    ("dec475baddfc4a1b", "Community Reg M-D Pokepaste (Dondozo Froslass)"),
    ("5311a8fdb289cd96", "Community Reg M-D Pokepaste (Life Orb Heatran)"),
    ("f18313b8f67a8a9b", "Community Reg M-D Pokepaste (Magma Storm Heatran)"),
    ("32e69c9689d4dbc8", "Community Reg M-D Pokepaste (Perish Flamigo Dozo)"),
    ("5a6b70b26e80e82f", "Community Reg M-D Pokepaste (Regidrago Charizard)"),
    ("d437543d05157e10", "Community Reg M-D Pokepaste (Regidrago Psyspam)"),
    ("9b247006cd6fa522", "Community Reg M-D Pokepaste (Regidrago Glimmora)"),
    ("199126b8041bb320", "Community Reg M-D Pokepaste (Regieleki Rain)"),
    ("f3691b4dd0592169", "Community Reg M-D Pokepaste (Terrakion Beat Up)"),
    ("bdb5a09fdeb3fb22", "Community Reg M-D Pokepaste (Latios Balance)"),
)

# Notable Regulation M-D newcomer species, items, and moves for coverage reporting
MD_NEWCOMER_SPECIES = frozenset({
    "heatran", "heatranmega", "dondozo", "tatsugiri", "tatsugiridroopy", "tatsugiristretchy",
    "latias", "latiasmega", "latios", "latiosmega", "regidrago", "regieleki", "regirock",
    "regice", "registeel", "volcanion", "glimmora", "glimmoramega", "swampert", "swampertmega",
    "sceptile", "sceptilemega", "blaziken", "blazikenmega", "chesnaught", "chesnaughtmega",
    "delphox", "delphoxmega", "greninja", "greninjabond", "greninjamega", "raichu",
    "raichumegax", "raichumegay", "chimecho", "chimechomega", "baxcalibur", "baxcaliburmega",
    "froslass", "froslassmega", "salamence", "salamencemega", "scovillain", "scovillainmega",
    "staraptor", "staraptormega", "golurk", "golurkmega", "meowstic", "meowsticmega",
    "crabominable", "crabominablemega", "magearna", "darkrai", "zeraora", "cresselia",
    "enamorus", "enamorustherian", "landorus", "thundurus", "tornadus", "suicune", "entei",
    "raikou", "articuno", "zapdos", "moltres", "mewtwo", "kyogre", "groudon", "rayquaza",
})
MD_NEWCOMER_ITEMS = frozenset({
    "assaultvest", "choicespecs", "choiceband", "choicescarf", "heatranite", "latiasite",
    "latiosite", "swampertite", "sceptilite", "blazikenite", "glimmoranite", "froslassite",
    "chesnaughtite", "delphoxite", "greninjite", "raichunitex", "raichunitey", "baxcalibrite",
    "chimechite", "staraptite", "golurkite", "scovillainite", "meowsticite", "crabominite",
})
MD_NEWCOMER_MOVES = frozenset({
    "orderup", "magmastorm", "mistball", "lusterpurge", "dragonenergy", "thundercage",
    "steameruption", "slackoff", "mortalspin",
})

NATURE_MODS: dict[str, tuple[str | None, str | None]] = {
    "Lonely": ("atk", "def"), "Brave": ("atk", "spe"), "Adamant": ("atk", "spa"), "Naughty": ("atk", "spd"),
    "Bold": ("def", "atk"), "Relaxed": ("def", "spe"), "Impish": ("def", "spa"), "Lax": ("def", "spd"),
    "Timid": ("spe", "atk"), "Hasty": ("spe", "def"), "Jolly": ("spe", "spa"), "Naive": ("spe", "spd"),
    "Modest": ("spa", "atk"), "Mild": ("spa", "def"), "Quiet": ("spa", "spe"), "Rash": ("spa", "spd"),
    "Calm": ("spd", "atk"), "Gentle": ("spd", "def"), "Sassy": ("spd", "spe"), "Careful": ("spd", "spa"),
    "Hardy": (None, None), "Docile": (None, None), "Serious": (None, None), "Bashful": (None, None),
    "Quirky": (None, None),
}

FORM_REPLACEMENTS: dict[str, str] = {
    "Indeedee ♀": "Indeedee-F",
    "Indeedee ♂": "Indeedee-M",
    "Meowstic ♀": "Meowstic-F",
    "Meowstic ♂": "Meowstic",
    "Basculegion ♀": "Basculegion-F",
    "Basculegion ♂": "Basculegion",
    "Oinkologne ♀": "Oinkologne-F",
    "Oinkologne ♂": "Oinkologne",
    "Indeedee [Female]": "Indeedee-F",
    "Indeedee [Male]": "Indeedee",
    "Basculegion [Female]": "Basculegion-F",
    "Basculegion [Male]": "Basculegion",
    "Arcanine [Hisuian Form]": "Arcanine-Hisui",
    "Ninetales [Alolan Form]": "Ninetales-Alola",
    "Typhlosion [Hisuian Form]": "Typhlosion-Hisui",
    "Samurott [Hisuian Form]": "Samurott-Hisui",
    "Zoroark [Hisuian Form]": "Zoroark-Hisui",
    "Rotom [Wash Rotom]": "Rotom-Wash",
    "Rotom [Heat Rotom]": "Rotom-Heat",
    "Rotom [Mow Rotom]": "Rotom-Mow",
    "Sinistcha [Masterpiece Form]": "Sinistcha-Masterpiece",
    "Sinistcha [Unremarkable Form]": "Sinistcha",
    "Maushold [Family of Four]": "Maushold",
    "Maushold [Family of Three]": "Maushold-Three",
    "Lycanroc [Dusk Form]": "Lycanroc-Dusk",
    "Tatsugiri [Curly Form]": "Tatsugiri",
    "Tatsugiri [Droopy Form]": "Tatsugiri-Droopy",
    "Tatsugiri [Stretchy Form]": "Tatsugiri-Stretchy",
    "Tatsugiri-Curly": "Tatsugiri",
}

POKEPAST_RE = re.compile(r"https?://pokepast\.es/([A-Za-z0-9]+)")
MD_TOUR_RE = re.compile(r"(?:\breg(?:ulation)?\s*m-?d\b|\bm-?d\b|reg-md)", re.IGNORECASE)
EV_LABELS = (("hp", "HP"), ("atk", "Atk"), ("def", "Def"), ("spa", "SpA"), ("spd", "SpD"), ("spe", "Spe"))


def to_id(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (text or "").lower())


def _ssl_ctx() -> ssl.SSLContext:
    return ssl.create_default_context(cafile=certifi.where())


def http_get(url: str, *, timeout: float = 30.0, accept: str = "*/*", retries: int = 3) -> str:
    last_exc: Exception | None = None
    for attempt in range(max(1, retries)):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": f"Mozilla/5.0 ({USER_AGENT})", "Accept": accept},
            )
            with urllib.request.urlopen(req, timeout=timeout, context=_ssl_ctx()) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(1.0 * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def http_get_json(url: str, *, timeout: float = 30.0) -> Any:
    return json.loads(http_get(url, timeout=timeout, accept="application/json"))


def normalize_newlines(text: str) -> str:
    return text.replace("\r\r\n", "\n").replace("\r\n", "\n").replace("\r", "\n").strip()


def load_dex_lookup() -> dict[str, dict[str, Any]]:
    raw = json.loads(DEX_JSON.read_text(encoding="utf-8"))
    by_id: dict[str, dict[str, Any]] = {}
    for sid, entry in raw.get("species", {}).items():
        by_id[to_id(sid)] = entry
        if entry.get("name"):
            by_id[to_id(entry["name"])] = entry
    return by_id


def infer_champions_sp(species_name: str, nature: str, moves: list[str], dex: dict[str, dict[str, Any]]) -> dict[str, int]:
    """Deterministic legal 66-SP Champions spread when an OTS source omits EVs."""
    info = dex.get(to_id(species_name)) or {}
    bs = info.get("baseStats") or {"hp": 80, "atk": 80, "def": 80, "spa": 80, "spd": 80, "spe": 80}
    plus, minus = NATURE_MODS.get(nature, (None, None))
    trick_room = minus == "spe" or any(to_id(m) == "trickroom" for m in moves)

    sp = {"hp": 0, "atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0}
    if plus in ("atk", "spa"):
        sp[plus] = 32
        if trick_room or bs.get("spe", 80) <= 60:
            sp["hp"] = 32
            sp["spd" if bs.get("spd", 80) >= bs.get("def", 80) else "def"] = 2
        else:
            sp["spe"] = 32
            sp["hp"] = 2
    elif plus == "spe":
        sp["spe"] = 32
        off = "spa" if bs.get("spa", 80) >= bs.get("atk", 80) else "atk"
        if max(bs.get("atk", 0), bs.get("spa", 0)) >= 85:
            sp[off] = 32
            sp["hp"] = 2
        else:
            sp["hp"] = 32
            sp["def" if bs.get("def", 80) <= bs.get("spd", 80) else "spd"] = 2
    elif plus in ("def", "spd"):
        sp["hp"] = 32
        sp[plus] = 20
        other_def = "spd" if plus == "def" else "def"
        sp[other_def] = 14
    else:
        off = "spa" if bs.get("spa", 80) >= bs.get("atk", 80) else "atk"
        sp[off] = 32
        if trick_room or bs.get("spe", 80) <= 65:
            sp["hp"] = 32
            sp["spd"] = 2
        else:
            sp["spe"] = 32
            sp["hp"] = 2
    assert sum(sp.values()) == 66 and max(sp.values()) <= 32
    return sp


def format_ev_line(sp: dict[str, int]) -> str:
    parts = [f"{int(sp.get(k, 0))} {lbl}" for k, lbl in EV_LABELS if int(sp.get(k, 0)) > 0]
    return "EVs: " + " / ".join(parts)


def strip_mega_header(species_part: str) -> str:
    s = species_part.strip()
    # Handle "Nickname (Species-Mega-X)" or "Species-Mega (M)"
    gender_suffix = ""
    gm = re.search(r"\s+\(([MF])\)$", s)
    if gm:
        gender_suffix = f" ({gm.group(1)})"
        s = s[: gm.start()].strip()
    pm = re.match(r"^(.*)\(([^()]+)\)$", s)
    if pm:
        nick = pm.group(1).strip()
        sp = FORM_REPLACEMENTS.get(pm.group(2).strip(), pm.group(2).strip())
        sp = re.sub(r"-Mega(?:-[XY])?$", "", sp)
        return f"{nick} ({sp}){gender_suffix}"
    s = FORM_REPLACEMENTS.get(s, s)
    s = re.sub(r"-Mega(?:-[XY])?$", "", s)
    return f"{s}{gender_suffix}"


def clean_and_enrich_export(
    raw_export: str,
    dex: dict[str, dict[str, Any]],
    *,
    meta_evs_by_species: dict[str, dict[str, int]] | None = None,
) -> tuple[str, str, int]:
    """Normalize Mega headers, Champions SP spreads, and missing EVs.

    Returns (normalized_export, ev_source, exact_ev_mons).
    """
    text = convert_export_to_champions(normalize_newlines(raw_export))
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
    out_blocks: list[str] = []
    exact_count = 0
    meta_count = 0
    inferred_count = 0

    for block in blocks:
        lines = [ln.rstrip() for ln in block.splitlines() if ln.strip() and not ln.strip().startswith("Tera Type:")]
        if not lines:
            continue
        header = lines[0]
        if "@" in header:
            sp_part, item_part = header.rsplit("@", 1)
            new_sp = strip_mega_header(sp_part)
            lines[0] = f"{new_sp} @ {item_part.strip()}"
        else:
            new_sp = strip_mega_header(header)
            lines[0] = new_sp

        # Determine canonical species name for lookup
        sp_clean = new_sp
        sp_clean = re.sub(r"\s+\([MF]\)$", "", sp_clean).strip()
        pm = re.match(r"^.*\(([^()]+)\)$", sp_clean)
        if pm:
            sp_clean = pm.group(1).strip()

        # Check ability legality against base species if Mega form ability was pasted
        sp_info = dex.get(to_id(sp_clean))
        if sp_info:
            raw_abs = sp_info.get("abilities")
            if isinstance(raw_abs, dict):
                legal_abs = [v for v in raw_abs.values() if v]
            elif isinstance(raw_abs, list):
                legal_abs = [v for v in raw_abs if v]
            else:
                legal_abs = []
            legal_ab_ids = {to_id(v) for v in legal_abs}
            for i, ln in enumerate(lines):
                if ln.startswith("Ability:"):
                    ab = ln.split(":", 1)[1].strip()
                    if legal_abs and to_id(ab) not in legal_ab_ids:
                        lines[i] = f"Ability: {legal_abs[0]}"
                    break

        if not any(ln.startswith("Level:") for ln in lines):
            ab_idx = next((i for i, ln in enumerate(lines) if ln.startswith("Ability:")), 0)
            lines.insert(ab_idx + 1, "Level: 50")

        has_evs = any(ln.startswith("EVs:") for ln in lines)
        if has_evs:
            exact_count += 1
        else:
            nature = "Serious"
            nat_idx = len(lines)
            for i, ln in enumerate(lines):
                if ln.endswith(" Nature"):
                    nature = ln[:-7].strip()
                    nat_idx = i
                    break
            moves = [ln[1:].strip() for ln in lines if ln.startswith("-")]
            meta_sp = (meta_evs_by_species or {}).get(to_id(sp_clean))
            if meta_sp and sum(int(v) for v in meta_sp.values()) > 0:
                lines.insert(nat_idx, format_ev_line(meta_sp))
                meta_count += 1
            else:
                inferred = infer_champions_sp(sp_clean, nature, moves, dex)
                lines.insert(nat_idx, format_ev_line(inferred))
                inferred_count += 1

        out_blocks.append("\n".join(lines))

    if inferred_count == 0 and meta_count == 0 and exact_count > 0:
        ev_source = "exact_pokepaste"
    elif exact_count > 0 and (inferred_count > 0 or meta_count > 0):
        ev_source = "partial_sp_completed"
    elif meta_count > 0 and inferred_count == 0:
        ev_source = "metavgc_sp"
    else:
        ev_source = "ots_nature_sp"

    return "\n\n".join(out_blocks).strip() + "\n", ev_source, exact_count


def cached_pokepaste(paste_id: str, cache_dir: Path, delay_s: float = 0.12) -> str:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cpath = cache_dir / f"{paste_id}.txt"
    if cpath.is_file():
        return normalize_newlines(cpath.read_text(encoding="utf-8"))
    raw = normalize_newlines(http_get(f"https://pokepast.es/{paste_id}/raw"))
    cpath.write_text(raw + "\n", encoding="utf-8", newline="\n")
    if delay_s > 0:
        time.sleep(delay_s)
    return raw


def discover_metavgc_md(
    cache_dir: Path,
    delay_s: float = 0.08,
    max_workers: int = 4,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    meta: dict[str, Any] = {"source": "metavgc", "slugs_discovered": 0, "sitemap_slugs": 0, "errors": []}
    slugs: set[str] = set()

    # 1. Discover all Reg M-D team pages via sitemap.xml (covers hundreds of real-EV tournament pokepastes!)
    try:
        sm_xml = http_get("https://metavgc.com/sitemap.xml", timeout=60.0, retries=4)
        sm_slugs = {
            m.group(1)
            for m in re.finditer(r"https?://metavgc\.com/teams/([a-z0-9][a-z0-9-]*m-?d[a-z0-9-]*)", sm_xml, re.IGNORECASE)
        }
        meta["sitemap_slugs"] = len(sm_slugs)
        slugs.update(sm_slugs)
    except Exception as exc:  # noqa: BLE001
        meta["errors"].append(f"sitemap.xml: {exc}")

    for list_url in (
        "https://metavgc.com/teams?regulation=reg-md",
        "https://metavgc.com/teams",
    ):
        try:
            html = http_get(list_url)
            for m in re.finditer(r"/teams/([a-z0-9][a-z0-9-]*reg-?m-?d[a-z0-9-]*)", html, re.IGNORECASE):
                slugs.add(m.group(1))
        except Exception as exc:  # noqa: BLE001
            meta["errors"].append(f"{list_url}: {exc}")

    # Also inspect /tournaments for any reg-md tournament pages
    try:
        thtml = http_get("https://metavgc.com/tournaments")
        tour_slugs = sorted({
            m.group(1)
            for m in re.finditer(r"/tournaments/([a-z0-9][a-z0-9-]*(?:reg-?m-?d|m-?d)[a-z0-9-]*)", thtml, re.IGNORECASE)
        })
        meta["tournament_pages"] = tour_slugs
        for ts in tour_slugs[:10]:
            try:
                page = http_get(f"https://metavgc.com/tournaments/{ts}")
                for m in re.finditer(r"/teams/([a-z0-9][a-z0-9-]{8,})", page, re.IGNORECASE):
                    if not m.group(1).startswith("featured"):
                        slugs.add(m.group(1))
            except Exception as exc:  # noqa: BLE001
                meta["errors"].append(f"tournament/{ts}: {exc}")
    except Exception as exc:  # noqa: BLE001
        meta["errors"].append(f"tournaments: {exc}")

    sorted_slugs = sorted(slugs)
    meta["slugs_discovered"] = len(sorted_slugs)
    meta_cache_dir = cache_dir / "_metavgc_meta"
    meta_cache_dir.mkdir(parents=True, exist_ok=True)

    def _fetch_slug(slug: str) -> tuple[dict[str, Any] | None, str | None]:
        url = f"https://metavgc.com/teams/{slug}"
        mpath = meta_cache_dir / f"{hashlib.sha1(slug.encode('utf-8')).hexdigest()[:16]}.json"
        try:
            if mpath.is_file():
                info = json.loads(mpath.read_text(encoding="utf-8"))
                if not info.get("paste_id"):
                    return None, None
                raw_export = cached_pokepaste(info["paste_id"], cache_dir, delay_s=0.0)
                return {**info, "raw_export": raw_export}, None

            page = http_get(url, timeout=25.0)
            pm = POKEPAST_RE.search(page)
            if not pm:
                mpath.write_text(json.dumps({"slug": slug, "paste_id": ""}), encoding="utf-8")
                return None, None
            paste_id = pm.group(1)
            unesc = page.replace('\\"', '"')
            player_m = re.search(r'"player":"([^"]+)"', unesc)
            tour_m = re.search(r'"tournament":"([^"]+)"', unesc)
            date_m = re.search(r'"tournamentDate":"([^"]+)"', unesc)
            title_m = re.search(r'"title":"([^"]+)"', unesc)
            info = {
                "source": "metavgc",
                "source_id": f"metavgc_{paste_id}",
                "source_url": url,
                "pokepaste_url": f"https://pokepast.es/{paste_id}",
                "paste_id": paste_id,
                "player": player_m.group(1) if player_m else "",
                "tournament": tour_m.group(1) if tour_m else "MetaVGC Reg M-D",
                "date": date_m.group(1) if date_m else "",
                "title": title_m.group(1) if title_m else slug,
            }
            mpath.write_text(json.dumps(info), encoding="utf-8")
            raw_export = cached_pokepaste(paste_id, cache_dir, delay_s=delay_s)
            return {**info, "raw_export": raw_export}, None
        except Exception as exc:  # noqa: BLE001
            return None, f"{slug}: {exc}"

    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futs = [pool.submit(_fetch_slug, s) for s in sorted_slugs]
        for fut in as_completed(futs):
            cand, err = fut.result()
            if cand is not None:
                candidates.append(cand)
            if err:
                meta["errors"].append(err)
    candidates.sort(key=lambda c: c["source_id"])
    return candidates, meta


def _limitless_mon_to_export(mon: dict[str, Any]) -> str:
    raw_name = str(mon.get("name") or mon.get("id") or "").strip()
    sp = FORM_REPLACEMENTS.get(raw_name, raw_name)
    # Normalize Limitless prefixed regional/special forme display names
    prefix_map = (
        ("Alolan ", "-Alola"),
        ("Hisuian ", "-Hisui"),
        ("Galarian ", "-Galar"),
        ("Paldean ", "-Paldea"),
    )
    for pref, suf in prefix_map:
        if sp.startswith(pref):
            sp = f"{sp[len(pref):].strip()}{suf}"
            break
    if sp.lower() in ("eternal flower floette", "floette"):
        # Only Eternal Flower Floette is legal in Champions Reg M-D; Limitless often drops the forme.
        sp = "Floette-Eternal"
    elif sp.lower().startswith("bloodmoon ursaluna"):
        sp = "Ursaluna-Bloodmoon"
    elif sp.lower() in ("low key toxtricity", "toxtricity low key"):
        sp = "Toxtricity-Low-Key"
    elif sp.lower() in ("amped toxtricity", "toxtricity amped"):
        sp = "Toxtricity"
    elif "tauros" in sp.lower() and "aqua" in sp.lower():
        sp = "Tauros-Paldea-Aqua"
    elif "tauros" in sp.lower() and "blaze" in sp.lower():
        sp = "Tauros-Paldea-Blaze"
    elif "tauros" in sp.lower() and "combat" in sp.lower():
        sp = "Tauros-Paldea-Combat"
    # Handle base Limitless IDs when name omits forme (e.g. tatsugiri-droopy, urshifu-rapid-strike, etc.)
    mid = str(mon.get("id") or "").lower()
    if mid.startswith("tatsugiri-") and "tatsugiri" in sp.lower() and "-" not in sp:
        forme = mid.split("-", 1)[1].capitalize()
        sp = "Tatsugiri" if forme == "Curly" else f"Tatsugiri-{forme}"
    elif mid in ("floette", "floette-eternal"):
        sp = "Floette-Eternal"
    elif mid == "toxtricity-low-key":
        sp = "Toxtricity-Low-Key"
    elif mid == "tauros-paldea-aqua":
        sp = "Tauros-Paldea-Aqua"
    elif mid == "tauros-paldea-blaze":
        sp = "Tauros-Paldea-Blaze"
    elif mid == "tauros-paldea-combat":
        sp = "Tauros-Paldea-Combat"
    elif mid.endswith("-hisui") and "-Hisui" not in sp:
        sp = f"{sp}-Hisui"
    elif mid.endswith("-alola") and "-Alola" not in sp:
        sp = f"{sp}-Alola"
    elif mid.endswith("-galar") and "-Galar" not in sp:
        sp = f"{sp}-Galar"
    elif mid.endswith("-paldea") and "-Paldea" not in sp:
        sp = f"{sp}-Paldea"
    elif mid == "indeedee-f":
        sp = "Indeedee-F"
    elif mid == "basculegion-f":
        sp = "Basculegion-F"
    elif mid == "meowstic-f":
        sp = "Meowstic-F"
    elif mid == "oinkologne-f":
        sp = "Oinkologne-F"
    elif mid == "rotom-wash":
        sp = "Rotom-Wash"
    elif mid == "rotom-heat":
        sp = "Rotom-Heat"
    elif mid == "rotom-mow":
        sp = "Rotom-Mow"
    elif mid == "rotom-frost":
        sp = "Rotom-Frost"
    elif mid == "rotom-fan":
        sp = "Rotom-Fan"
    elif mid == "lycanroc-dusk":
        sp = "Lycanroc-Dusk"
    elif mid == "lycanroc-midnight":
        sp = "Lycanroc-Midnight"
    elif mid == "enamorus-therian":
        sp = "Enamorus-Therian"
    elif mid == "landorus-therian":
        sp = "Landorus-Therian"
    elif mid == "thundurus-therian":
        sp = "Thundurus-Therian"
    elif mid == "tornadus-therian":
        sp = "Tornadus-Therian"

    item = str(mon.get("item") or "").strip()
    if item.lower() in ("none", "no item", "-"):
        item = ""
    elif item.lower() == "miracle speed":
        item = "Miracle Seed"
    ability = str(mon.get("ability") or "").strip()
    nature = str(mon.get("nature") or "Serious").strip()
    nature_fixes = {
        "adament": "Adamant",
        "timin": "Timid",
        "joly": "Jolly",
        "modes": "Modest",
        "carefull": "Careful",
        "impih": "Impish",
    }
    nature = nature_fixes.get(nature.lower(), nature)
    attacks = [str(a).strip() for a in (mon.get("attacks") or mon.get("moves") or []) if str(a).strip()]

    lines = [f"{sp} @ {item}" if item else sp]
    if ability:
        lines.append(f"Ability: {ability}")
    lines.append("Level: 50")
    lines.append(f"{nature} Nature")
    for mv in attacks[:4]:
        lines.append(f"- {mv}")
    return "\n".join(lines)


def discover_limitless_md(limit: int = 100) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    meta: dict[str, Any] = {"source": "limitless_vgc", "tournaments_matched": [], "errors": []}
    try:
        tours = http_get_json(f"https://play.limitlesstcg.com/api/tournaments?game=VGC&limit={limit}")
    except Exception as exc:  # noqa: BLE001
        meta["errors"].append(f"list: {exc}")
        return candidates, meta

    for t in tours:
        label = f"{t.get('format') or ''} {t.get('name') or ''}"
        if not MD_TOUR_RE.search(label):
            continue
        tid = t["id"]
        tinfo = {
            "id": tid,
            "name": t.get("name"),
            "format": t.get("format"),
            "players": t.get("players"),
            "date": t.get("date"),
            "standings_fetched": 0,
            "decklists_extracted": 0,
        }
        try:
            standings = http_get_json(f"https://play.limitlesstcg.com/api/tournaments/{tid}/standings")
            if isinstance(standings, list):
                tinfo["standings_fetched"] = len(standings)
                for rank_idx, row in enumerate(standings, start=1):
                    dl = row.get("decklist")
                    if not isinstance(dl, list) or len(dl) != 6:
                        continue
                    export = "\n\n".join(_limitless_mon_to_export(m) for m in dl) + "\n"
                    player = str(row.get("name") or f"player_{rank_idx}")
                    placing = row.get("placing", rank_idx)
                    candidates.append({
                        "source": "limitless_vgc",
                        "source_id": f"limitless_{tid}_{placing}_{re.sub(r'[^a-z0-9]+', '_', player.lower()).strip('_')[:20]}",
                        "source_url": f"https://play.limitlesstcg.com/tournament/{tid}/standings",
                        "pokepaste_url": "",
                        "paste_id": "",
                        "player": player,
                        "tournament": str(t.get("name") or tid),
                        "date": str(t.get("date") or ""),
                        "title": f"#{placing} {player} at {t.get('name')}",
                        "raw_export": export,
                    })
                    tinfo["decklists_extracted"] += 1
        except Exception as exc:  # noqa: BLE001
            meta["errors"].append(f"{tid}: {exc}")
        meta["tournaments_matched"].append(tinfo)
    return candidates, meta


def discover_vgcpastes_md(cache_dir: Path, delay_s: float = 0.12) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    meta: dict[str, Any] = {"source": "vgcpastes", "tabs": [], "md_tabs_found": [], "errors": []}
    try:
        html = http_get(f"https://docs.google.com/spreadsheets/d/{VGC_PASTES_SHEET_ID}/htmlview")
        tabs = [
            {"name": m.group(1), "gid": m.group(2)}
            for m in re.finditer(r'name:\s*"([^"]+)",\s*pageUrl:[^}]+?gid:\s*"(\d+)"', html)
        ]
        meta["tabs"] = tabs
        md_tabs = [t for t in tabs if re.search(r"m-?d\b", t["name"], re.IGNORECASE)]
        meta["md_tabs_found"] = md_tabs
        for tab in md_tabs:
            csv_url = (
                f"https://docs.google.com/spreadsheets/d/{VGC_PASTES_SHEET_ID}/export"
                f"?format=csv&gid={tab['gid']}"
            )
            csv_text = http_get(csv_url)
            rows = list(csv.reader(io.StringIO(csv_text)))
            header_idx = next((i for i, r in enumerate(rows) if r and r[0].strip() == "Team ID"), None)
            if header_idx is None:
                continue
            header = rows[header_idx]
            col = {name.strip(): idx for idx, name in enumerate(header) if name.strip()}
            paste_col = col.get("Pokepaste")
            if paste_col is None:
                continue
            desc_col = col.get("Team Description", 1)
            for row in rows[header_idx + 1 :]:
                if len(row) <= paste_col:
                    continue
                pm = POKEPAST_RE.search(row[paste_col])
                if not pm:
                    continue
                paste_id = pm.group(1)
                team_id = row[0].strip() or paste_id[:8]
                desc = row[desc_col].strip() if desc_col < len(row) else ""
                try:
                    raw_export = cached_pokepaste(paste_id, cache_dir, delay_s=delay_s)
                    candidates.append({
                        "source": "vgcpastes",
                        "source_id": f"vgcpastes_{team_id}",
                        "source_url": f"https://docs.google.com/spreadsheets/d/{VGC_PASTES_SHEET_ID}/edit#gid={tab['gid']}",
                        "pokepaste_url": f"https://pokepast.es/{paste_id}",
                        "paste_id": paste_id,
                        "player": "",
                        "tournament": f"VGCPastes {tab['name']}",
                        "date": "",
                        "title": f"{team_id} {desc}".strip(),
                        "raw_export": raw_export,
                    })
                except Exception as exc:  # noqa: BLE001
                    meta["errors"].append(f"{team_id}/{paste_id}: {exc}")
    except Exception as exc:  # noqa: BLE001
        meta["errors"].append(str(exc))
    return candidates, meta


def discover_seeded_pastes(extra_pastes: list[str], cache_dir: Path, delay_s: float = 0.12) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    meta: dict[str, Any] = {"source": "seeded_pokepastes", "errors": []}
    items: list[tuple[str, str]] = list(SEEDED_MD_PASTES)
    for raw in extra_pastes:
        pm = POKEPAST_RE.search(raw)
        pid = pm.group(1) if pm else raw.strip().strip("/")
        if pid:
            items.append((pid, "User-supplied Reg M-D Pokepaste"))
    seen: set[str] = set()
    for paste_id, desc in items:
        if paste_id in seen:
            continue
        seen.add(paste_id)
        try:
            raw_export = cached_pokepaste(paste_id, cache_dir, delay_s=delay_s)
            candidates.append({
                "source": "pokepaste_seeded",
                "source_id": f"paste_{paste_id}",
                "source_url": f"https://pokepast.es/{paste_id}",
                "pokepaste_url": f"https://pokepast.es/{paste_id}",
                "paste_id": paste_id,
                "player": "",
                "tournament": desc,
                "date": "",
                "title": f"Pokepaste {paste_id}",
                "raw_export": raw_export,
            })
        except Exception as exc:  # noqa: BLE001
            meta["errors"].append(f"{paste_id}: {exc}")
    return candidates, meta


NODE_VALIDATOR_JS = r"""
const fs = require('fs');
const showdownRoot = process.argv[2];
const formatId = process.argv[3];
const inputPath = process.argv[4];
const { Teams, TeamValidator, toID } = require(showdownRoot);
const validator = new TeamValidator(formatId);
const items = JSON.parse(fs.readFileSync(inputPath, 'utf8'));
const results = items.map((item) => {
  try {
    const team = Teams.import(item.export);
    if (!team || team.length !== 6) {
      return { idx: item.idx, ok: false, problems: [`Expected 6 Pokemon, parsed ${team ? team.length : 0}`] };
    }
    const problems = validator.validateTeam(team);
    if (problems && problems.length) {
      return { idx: item.idx, ok: false, problems };
    }
    const packed = Teams.pack(team);
    const runtime = team.map((m, i) => ({
      name: `r${i}`,
      species: m.species || m.name,
      item: m.item || '',
      ability: m.ability || '',
      moves: Array.isArray(m.moves) ? m.moves.slice() : [],
      nature: m.nature || 'Serious',
      evs: Object.assign({ hp: 0, atk: 0, def: 0, spa: 0, spd: 0, spe: 0 }, m.evs || {}),
      ivs: Object.assign({ hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31 }, m.ivs || {}),
      gender: m.gender || '',
      level: m.level || 50,
    }));
    const speciesIds = runtime.map((m) => toID(m.species)).sort();
    const itemIds = runtime.map((m) => toID(m.item));
    const moveIds = runtime.flatMap((m) => m.moves.map((mv) => toID(mv)));
    return {
      idx: item.idx,
      ok: true,
      problems: [],
      packed_team: packed,
      runtime_team: runtime,
      species: runtime.map((m) => m.species),
      species_ids_sorted: speciesIds,
      item_ids: itemIds,
      move_ids: moveIds,
    };
  } catch (err) {
    return { idx: item.idx, ok: false, problems: [String(err && err.message || err)] };
  }
});
process.stdout.write(JSON.stringify(results));
"""


def validate_batch_showdown(exports: list[dict[str, Any]], showdown_root: Path, format_id: str) -> list[dict[str, Any]]:
    import tempfile

    with tempfile.TemporaryDirectory(prefix="md-val-") as tmpd:
        inp = Path(tmpd) / "inputs.json"
        js = Path(tmpd) / "validate.js"
        inp.write_text(json.dumps(exports), encoding="utf-8")
        js.write_text(NODE_VALIDATOR_JS, encoding="utf-8")
        proc = subprocess.run(
            ["node", str(js), str(showdown_root.resolve()), format_id, str(inp)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Showdown batch validator failed: {proc.stderr}\n{proc.stdout}")
        return json.loads(proc.stdout)


def family_hash(species_ids_sorted: list[str]) -> str:
    return hashlib.sha256("|".join(sorted(species_ids_sorted)).encode("utf-8")).hexdigest()


def packed_family_hash(packed: str) -> str:
    sp = []
    for raw in packed.split("]"):
        parts = raw.split("|")
        if len(parts) >= 2:
            sp.append(to_id(parts[1] or parts[0]))
    return family_hash(sp)


# ev_source (how the export got its stat points) -> how the Battle Helper may use them.
SPREAD_BASIS = {
    "exact_pokepaste": "published",
    "metavgc_sp": "inferred",  # a per-species meta spread, not this team's own
    "partial_sp_completed": "partial",
    "ots_nature_sp": "inferred",
}


def write_helper_manifest(teams: list[dict[str, Any]], out_dir: Path) -> Path:
    """Write the manifest the Battle Helper's team index reads beside the exports.

    Spreads completed by ``infer_champions_sp`` are marked ``inferred``/``partial``;
    the helper drops them rather than presenting a guess as a published spread.
    """
    labels = {"metavgc": "MetaVGC", "limitless_vgc": "Limitless", "pokepaste_seeded": "Pokepaste"}
    rows = []
    for t in teams:
        source = str(t.get("source") or "")
        detail = " · ".join(str(x) for x in (t.get("player"), t.get("tournament")) if x)
        rows.append({
            "file": t["file"],
            "team_id": t["team_id"],
            "paste_id": str(t.get("pokepaste_url") or "").rpartition("/")[2],
            "source": source,
            "source_name": f"{labels.get(source, source)} {detail}".strip(),
            "source_url": t.get("pokepaste_url") or t.get("source_url") or "",
            "description": t.get("title") or "",
            "spread_basis": SPREAD_BASIS.get(str(t.get("ev_source")), "inferred"),
        })
    path = out_dir / "manifest.json"
    payload = {
        "schema": "helper-public-teams-v1",
        "regulation": "MD",
        "format_id": FORMAT_ID,
        "generator": "scripts/fetch_md_competitive_teams.py",
        "teams": rows,
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "teams/reg_md_competitive")
    ap.add_argument("--manifest", type=Path, default=ROOT / "data/reg_md/md_competitive_teams.json")
    ap.add_argument("--roster-out", type=Path, default=ROOT / "data/reg_md/md_train_roster_v1.json")
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "build/md_pokepaste_cache")
    ap.add_argument("--showdown-root", type=Path, default=SHOWDOWN_ROOT,
                    help="Pinned Showdown checkout (default: from data/<reg>/showdown_*_manifest.json)")
    ap.add_argument("--extra-pastes", nargs="*", default=[])
    ap.add_argument("--limitless-limit", type=int, default=100)
    ap.add_argument("--delay", type=float, default=0.10)
    ap.add_argument("--helper-manifest-only", action="store_true",
                    help="only rewrite <out-dir>/manifest.json from --manifest (no network)")
    args = ap.parse_args()
    if args.helper_manifest_only:
        teams = json.loads(args.manifest.read_text(encoding="utf-8"))["teams"]
        print(f"wrote {write_helper_manifest(teams, args.out_dir)} ({len(teams)} teams)")
        return 0
    if args.showdown_root is None:
        from src.doubles.selfplay.common import showdown_engine_root
        args.showdown_root = showdown_engine_root()

    dex = load_dex_lookup()
    all_candidates: list[dict[str, Any]] = []
    source_reports: dict[str, Any] = {}

    print("[1/4] Fetching MetaVGC Reg M-D teams...", flush=True)
    mv_cands, mv_meta = discover_metavgc_md(args.cache_dir, delay_s=args.delay)
    all_candidates.extend(mv_cands)
    source_reports["metavgc"] = {**mv_meta, "fetched": len(mv_cands)}
    print(f"      MetaVGC: {len(mv_cands)} teams fetched (errors={len(mv_meta['errors'])})", flush=True)

    print("[2/4] Fetching Limitless VGC Reg M-D tournament standings...", flush=True)
    lm_cands, lm_meta = discover_limitless_md(limit=args.limitless_limit)
    all_candidates.extend(lm_cands)
    source_reports["limitless_vgc"] = {**lm_meta, "fetched": len(lm_cands)}
    print(f"      Limitless VGC: {len(lm_cands)} teams from {len(lm_meta['tournaments_matched'])} M-D tours", flush=True)

    print("[3/4] Checking VGCPastes sheet for Champions M-D tab...", flush=True)
    vp_cands, vp_meta = discover_vgcpastes_md(args.cache_dir, delay_s=args.delay)
    all_candidates.extend(vp_cands)
    source_reports["vgcpastes"] = {**vp_meta, "fetched": len(vp_cands)}
    print(f"      VGCPastes: {len(vp_meta['md_tabs_found'])} M-D tabs, {len(vp_cands)} teams fetched", flush=True)

    print("[4/4] Fetching seeded/extra Reg M-D Pokepastes...", flush=True)
    sd_cands, sd_meta = discover_seeded_pastes(args.extra_pastes, args.cache_dir, delay_s=args.delay)
    all_candidates.extend(sd_cands)
    source_reports["seeded_pokepastes"] = {**sd_meta, "fetched": len(sd_cands)}
    print(f"      Seeded Pokepastes: {len(sd_cands)} teams fetched", flush=True)

    # Normalize & batch-validate against Showdown fa76963
    batch_inputs = []
    enriched_meta = []
    for idx, cand in enumerate(all_candidates):
        norm_export, ev_source, exact_ev_mons = clean_and_enrich_export(cand["raw_export"], dex)
        batch_inputs.append({"idx": idx, "export": norm_export})
        enriched_meta.append((norm_export, ev_source, exact_ev_mons))

    val_results = validate_batch_showdown(batch_inputs, args.showdown_root, FORMAT_ID)
    res_by_idx = {r["idx"]: r for r in val_results}

    # Deduplicate by exact packed team (keep highest-fidelity EV source & most exact EV mons first!)
    ev_rank = {"exact_pokepaste": 0, "partial_sp_completed": 1, "metavgc_sp": 2, "ots_nature_sp": 3}
    order = sorted(
        range(len(all_candidates)),
        key=lambda i: (ev_rank.get(enriched_meta[i][1], 9), -enriched_meta[i][2], i),
    )

    valid_teams: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen_packed: dict[str, str] = {}
    exact_duplicates = 0

    for i in order:
        cand = all_candidates[i]
        norm_export, ev_source, exact_ev_mons = enriched_meta[i]
        res = res_by_idx[i]
        if not res["ok"]:
            rejected.append({
                "source": cand["source"],
                "source_id": cand["source_id"],
                "source_url": cand["source_url"],
                "pokepaste_url": cand["pokepaste_url"],
                "player": cand["player"],
                "tournament": cand["tournament"],
                "problems": res["problems"],
            })
            continue
        packed = res["packed_team"]
        if packed in seen_packed:
            exact_duplicates += 1
            continue
        fam = family_hash(res["species_ids_sorted"])
        highlights_species = sorted(set(res["species_ids_sorted"]) & MD_NEWCOMER_SPECIES)
        highlights_items = sorted(set(res["item_ids"]) & MD_NEWCOMER_ITEMS)
        highlights_moves = sorted(set(res["move_ids"]) & MD_NEWCOMER_MOVES)
        team_idx = len(valid_teams) + 1
        safe_id = re.sub(r"[^a-z0-9_-]+", "_", cand["source_id"].lower()).strip("_")[:48]
        team_id = f"md_{team_idx:04d}_{safe_id}"
        seen_packed[packed] = team_id
        valid_teams.append({
            "team_id": team_id,
            "family_id": fam,
            "source": cand["source"],
            "source_url": cand["source_url"],
            "pokepaste_url": cand["pokepaste_url"],
            "player": cand["player"],
            "tournament": cand["tournament"],
            "date": cand["date"],
            "title": cand["title"],
            "ev_source": ev_source,
            "exact_ev_mons": exact_ev_mons,
            "species": res["species"],
            "md_newcomer_highlights": {
                "species": highlights_species,
                "items": highlights_items,
                "moves": highlights_moves,
            },
            "has_md_newcomer": bool(highlights_species or highlights_items or highlights_moves),
            "packed_team": packed,
            "runtime_team": res["runtime_team"],
            "export": norm_export,
        })

    # Write clean validated .txt exports
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for old in args.out_dir.glob("*.txt"):
        old.unlink()
    for t in valid_teams:
        fname = f"{t['team_id']}.txt"
        (args.out_dir / fname).write_text(t["export"], encoding="utf-8", newline="\n")
        t["file"] = fname
    write_helper_manifest(valid_teams, args.out_dir)

    source_counts = dict(Counter(t["source"] for t in valid_teams))
    ev_source_counts = dict(Counter(t["ev_source"] for t in valid_teams))
    unique_families = len({t["family_id"] for t in valid_teams})
    newcomer_team_count = sum(1 for t in valid_teams if t["has_md_newcomer"])
    species_counter = Counter(sp for t in valid_teams for sp in t["species"])

    manifest = {
        "schema": "md-competitive-teams-v1",
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "format_id": FORMAT_ID,
        "showdown_commit": "fa76963dc18f29769c412915476caec2864aff5a",
        "total_candidates": len(all_candidates),
        "valid_unique_teams": len(valid_teams),
        "unique_families": unique_families,
        "exact_duplicates_dropped": exact_duplicates,
        "rejected_count": len(rejected),
        "teams_with_md_newcomers": newcomer_team_count,
        "by_source": source_counts,
        "by_ev_source": ev_source_counts,
        "top_species": species_counter.most_common(25),
        "source_reports": source_reports,
        "teams": [{k: v for k, v in t.items() if k != "export"} for t in valid_teams],
        "rejected": rejected,
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # Build combined M-D training roster (921 carryover M-C + dev-pool-disjoint real M-D competitive teams)
    dev_pool = json.loads(DEV_POOL_JSON.read_text(encoding="utf-8"))
    dev_families = {t["family_id"] for t in dev_pool["teams"]}
    dev_species_fams = {family_hash([to_id(s) for s in t["species"]]) for t in dev_pool["teams"]}
    reserved_fams = dev_families | dev_species_fams

    carryover = json.loads(CARRYOVER_ROSTER_JSON.read_text(encoding="utf-8"))
    carryover_packed: list[str] = list(carryover["packed_teams"])
    carryover_set = set(carryover_packed)

    md_added_packed: list[str] = []
    md_added_ids: list[str] = []
    dev_overlap_excluded: list[str] = []
    all_fams = {packed_family_hash(p) for p in carryover_packed}

    for t in valid_teams:
        if t["family_id"] in reserved_fams:
            dev_overlap_excluded.append(t["team_id"])
            continue
        if t["packed_team"] in carryover_set:
            continue
        md_added_packed.append(t["packed_team"])
        md_added_ids.append(t["team_id"])
        all_fams.add(t["family_id"])

    combined_packed = carryover_packed + md_added_packed
    carryover_indices = list(range(len(carryover_packed)))
    md_indices = list(range(len(carryover_packed), len(combined_packed)))

    roster_payload = {
        "schema": "md-train-roster-v1",
        "format_id": FORMAT_ID,
        "showdown_commit": "fa76963dc18f29769c412915476caec2864aff5a",
        "fetched_at_utc": manifest["fetched_at_utc"],
        "teams": len(combined_packed),
        "families": len(all_fams),
        "carryover_count": len(carryover_packed),
        "md_competitive_count": len(md_added_packed),
        "dev_pool_overlap_excluded": dev_overlap_excluded,
        "family_disjoint_from_md_dev_pool": True,
        "carryover_indices": carryover_indices,
        "md_indices": md_indices,
        "md_team_ids": md_added_ids,
        "packed_teams": combined_packed,
    }
    args.roster_out.parent.mkdir(parents=True, exist_ok=True)
    args.roster_out.write_text(json.dumps(roster_payload, indent=2) + "\n", encoding="utf-8")

    summary = {
        "valid_real_md_teams": len(valid_teams),
        "real_md_families": unique_families,
        "teams_with_md_newcomers": newcomer_team_count,
        "rejected": len(rejected),
        "exact_duplicates": exact_duplicates,
        "by_source": source_counts,
        "by_ev_source": ev_source_counts,
        "combined_roster_teams": len(combined_packed),
        "combined_roster_carryover": len(carryover_packed),
        "combined_roster_real_md": len(md_added_packed),
        "dev_pool_overlap_excluded": len(dev_overlap_excluded),
        "manifest": str(args.manifest),
        "roster": str(args.roster_out),
    }
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
