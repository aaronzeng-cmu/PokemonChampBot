"""Fetch, validate, and build a spread-prioritized Regulation M-D Champions Singles (BSS) corpus.

Discovers and validates Singles (6v6 bring-3 BSS, ``REGULATION.singles_format``) teams from:
  1. Tox Hatena Blog 2026 Japanese Top-20 BSS English Pokepastes (exact published human spreads)
  2. Local curated Singles Pokepaste pool (``teams/singles_opponents/*.txt``)
  3. Live Season M-9 ``championsbattledata.com`` Singles in-game usage, teammate graphs, and
     real in-game stat-point spreads (to cover Regulation M-D newcomers like Mega Heatran,
     Mega Latios/Latias, Choice items, Assault Vest, Dondozo, Regis, and Mega Golisopod
     without inventing arbitrary heuristic spreads)

Every team is strictly validated on BOTH:
  - Pinned Pokémon Showdown ``fa76963`` ``TeamValidator(REGULATION.singles_format)``
  - Native ``pikapro==0.3.0`` ``pk.validate(packed, REGULATION.singles_format)``

Outputs:
  - ``teams/reg_md_singles/*.txt`` + ``manifest.json``
  - ``data/reg_md/md_singles_teams.json``
  - ``config/selfplay/md_singles_eval_panel_v1.json`` (sealed family-disjoint eval panel)
  - ``data/reg_md/md_singles_train_roster_v1.json`` (family-disjoint training roster with
    ``exact_indices`` vs ``m9_cbd_indices`` for spread-prioritized self-play sampling)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import ssl
import subprocess
import sys
import tempfile
import time
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import certifi

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION  # noqa: E402
from src.doubles.selfplay.common import showdown_engine_root  # noqa: E402
from src.doubles.selfplay.pikapro_env import load_pikapro  # noqa: E402
from scripts.fetch_md_competitive_teams import (  # noqa: E402
    MD_NEWCOMER_ITEMS,
    MD_NEWCOMER_MOVES,
    MD_NEWCOMER_SPECIES,
    NODE_VALIDATOR_JS,
    POKEPAST_RE,
    cached_pokepaste,
    clean_and_enrich_export,
    family_hash,
    format_ev_line,
    load_dex_lookup,
    to_id,
    validate_batch_showdown,
)

FORMAT_ID = REGULATION.singles_format
USER_AGENT = "Mozilla/5.0 (PokemonChampBot-MD-Singles-Fetcher/1.0)"

# Key Regulation M-D Singles species prioritized first when sampling live Season M-9 championsbattledata.com.
# When ``include_all_species=True`` (used by the expanded fetcher), every remaining legal Current/Singles
# species in the live CBD index is appended after this core list.
M9_SINGLES_CORE_SPECIES = (
    # Live Season M-9 Singles Top-50 + M-D newcomers + human-panel coverage targets
    "primarina", "garchomp", "golisopod", "heatran", "latios", "salamence",
    "rillaboom", "meowscarada", "hippowdon", "dragonite", "latias", "mimikyu",
    "archaludon", "corviknight", "basculegion", "gliscor", "charizard", "lucario",
    "regieleki", "gyarados", "gholdengo", "zangoose", "greninja", "baxcalibur",
    "aegislash", "metagross", "cinderace", "blaziken", "tyranitar", "gengar",
    "dondozo", "meganium", "mawile", "rotomwash", "rotomheat", "ninetalesalola",
    "kingambit", "goodrahisui", "scizor", "umbreon", "glimmora", "porygonz",
    "sneasler", "grimmsnarl", "indeedee", "slowkinggalar", "swampert", "staraptor",
    "ceruledge", "floetteeternal", "sharpedo", "regice", "regidrago", "registeel",
    "regirock", "incineroar", "annihilape", "froslass", "chandelure", "terrakion",
    "cobalion", "raichu", "excadrill", "hydreigon", "milotic", "volcanion",
    "whimsicott", "clawitzer", "sylveon", "feraligatr", "kangaskhan", "aggron",
    "tatsugiri", "clefable", "espeon", "weavile", "toxapex", "bellibolt",
    "dragapult", "volcarona", "skarmory", "lopunny", "starmie", "mamoswine",
    "snorlax", "scolipede", "skeledirge", "samurotthisui", "arcaninehisui", "pelipper",
    "venusaur", "blastoise", "gardevoir", "gallade", "alakazam", "abomasnow",
    "slowbro", "hatterene", "sinistcha", "palafin", "armarouge", "typhlosionhisui",
)


def http_get(url: str, *, timeout: float = 25.0, retries: int = 3) -> str:
    ctx = ssl.create_default_context(cafile=certifi.where())
    last_exc: Exception | None = None
    for attempt in range(max(1, retries)):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(1.0 * (attempt + 1))
    assert last_exc is not None
    raise last_exc


def discover_tox_2026_singles(cache_dir: Path, delay_s: float = 0.08) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Discover all 2026 Japanese Top-20 BSS English Pokepastes from tox.hatenablog.com."""
    candidates: list[dict[str, Any]] = []
    meta: dict[str, Any] = {"source": "tox_bss_2026", "articles": [], "errors": []}
    urls: set[str] = set()
    for index_url in ("https://tox.hatenablog.com/archive", "https://tox.hatenablog.com/"):
        try:
            html = http_get(index_url)
            urls.update(re.findall(r"https://tox\.hatenablog\.com/entry/2026/[^\"'<\s]+", html))
        except Exception as exc:  # noqa: BLE001
            meta["errors"].append(f"{index_url}: {exc}")

    seen_pids: set[str] = set()
    for art_url in sorted(urls):
        slug = art_url.rsplit("/", 1)[-1]
        # Skip monthly challenge monotype/gimmick editions only? Keep all real ranked/dream league; tag challenge separately
        is_monthly = "monthly_challenge" in slug.lower()
        try:
            html = http_get(art_url)
            pids = sorted(set(POKEPAST_RE.findall(html)))
            meta["articles"].append({"url": art_url, "pastes": len(pids), "is_monthly": is_monthly})
            for pid in pids:
                if pid in seen_pids:
                    continue
                seen_pids.add(pid)
                try:
                    raw = cached_pokepaste(pid, cache_dir, delay_s=delay_s)
                    candidates.append({
                        "source": "tox_bss_challenge" if is_monthly else "tox_bss_ranked",
                        "source_id": f"tox_{pid}",
                        "source_url": art_url,
                        "pokepaste_url": f"https://pokepast.es/{pid}",
                        "paste_id": pid,
                        "title": slug[:80],
                        "raw_export": raw,
                    })
                except Exception as exc:  # noqa: BLE001
                    meta["errors"].append(f"{pid}: {exc}")
        except Exception as exc:  # noqa: BLE001
            meta["errors"].append(f"{art_url}: {exc}")
    return candidates, meta


def discover_local_singles() -> list[dict[str, Any]]:
    """Include any validated local teams in teams/singles_opponents/."""
    out: list[dict[str, Any]] = []
    pdir = ROOT / "teams/singles_opponents"
    if not pdir.is_dir():
        return out
    for txt in sorted(pdir.glob("*.txt")):
        out.append({
            "source": "local_singles_pool",
            "source_id": txt.stem,
            "source_url": str(txt.relative_to(ROOT)),
            "pokepaste_url": "",
            "paste_id": "",
            "title": txt.stem,
            "raw_export": txt.read_text(encoding="utf-8", errors="replace"),
        })
    return out


def fetch_cbd_m9_singles_sets(
    cache_path: Path,
    dex: dict[str, dict[str, Any]],
    *,
    max_species: int = 56,
    include_all_species: bool = False,
    delay_s: float = 0.12,
    refresh: bool = False,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Fetch live Season M-9 in-game Champions Singles data (real spreads, items, moves, teammates)."""
    from src.battle_helper.providers.champions_battle_data import normalize_species_id
    from src.battle_helper.upstream_data import UpstreamClient, normalize_battle

    if cache_path.is_file() and not refresh:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("species"):
            return cached["species"], cached.get("provenance", {})

    client = UpstreamClient(timeout=25.0, delay=delay_s)
    index = client.index()
    by_id: dict[str, dict[str, Any]] = {}
    for entry in index.get("pokemon") or []:
        sid = normalize_species_id(entry.get("name"), showdown_id=entry.get("showdownId"))
        if not sid:
            continue
        if any(
            isinstance(s, dict) and s.get("season") == "Current" and s.get("format") == "Singles"
            for s in (entry.get("battleDataCsvs") or ())
        ):
            by_id[sid] = entry

    wanted = [sp for sp in M9_SINGLES_CORE_SPECIES if sp in by_id]
    if include_all_species:
        seen_w = set(wanted)
        for sid in sorted(by_id):
            if sid not in seen_w:
                wanted.append(sid)
                seen_w.add(sid)
    if max_species > 0:
        wanted = wanted[:max_species]

    species_data: dict[str, dict[str, Any]] = {}
    errors: list[str] = []
    for idx_i, sid in enumerate(wanted, 1):
        entry = by_id[sid]
        try:
            route = None if entry.get("showdownId") else str(entry.get("slug") or entry.get("battleName") or "")
            raw = client.battle("Singles", sid, route=route)
            norm = normalize_battle(raw, entry, "Singles", sid)
            species_data[sid] = norm
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{sid}: {exc}")
        if idx_i % 25 == 0 or idx_i == len(wanted):
            print(f"      CBD M9 Singles fetched {idx_i}/{len(wanted)} species (ok={len(species_data)})", flush=True)

    seasons = index.get("seasons") or []
    cur_season = next((s for s in seasons if s != "Current"), "Current")
    prov = {
        "source": "championsbattledata.com",
        "format": "Singles",
        "season": cur_season,
        "generated_at": str(index.get("generatedAt") or ""),
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "index_singles_species_available": len(by_id),
        "species_fetched": len(species_data),
        "errors": errors,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({"provenance": prov, "species": species_data}, indent=2), encoding="utf-8")
    return species_data, prov


def lookup_cbd_singles_spread(
    species_name: str,
    preferred_nature: str | None,
    cbd_species: dict[str, dict[str, Any]],
) -> tuple[dict[str, int], str] | None:
    """Return a legal real in-game Season M-9 Singles ``(sp_dict, nature)`` for a species, if available.

    When ``preferred_nature`` is provided (e.g. from an OTS team sheet), prefers a CBD spread with that
    nature; otherwise picks the top-usage legal spread and its nature (falling back to the species's top
    CBD nature if a spread omits nature).
    """
    sid = to_id(species_name)
    candidates = [sid]
    if sid.endswith(("mega", "megax", "megay", "megaz")):
        candidates.append(re.sub(r"mega[xyz]?$", "", sid))
    entry = next((cbd_species[c] for c in candidates if c in cbd_species), None)
    if not entry:
        return None

    legal_spreads: list[tuple[dict[str, int], str]] = []
    raw_natures = [str(n.get("name")).strip() for n in (entry.get("natures") or []) if isinstance(n, dict) and n.get("name")]
    for sp in (entry.get("spreads") or []):
        if not isinstance(sp, dict) or not isinstance(sp.get("points"), dict):
            continue
        pts = {k: int(v) for k, v in sp["points"].items() if int(v) > 0}
        if not pts or sum(pts.values()) > 66 or any(v > 32 for v in pts.values()):
            continue
        nat = str(sp.get("nature") or "").strip() or (raw_natures[0] if raw_natures else "")
        if nat:
            legal_spreads.append((pts, nat))
    if not legal_spreads:
        return None
    if preferred_nature:
        pref_id = to_id(preferred_nature)
        for pts, nat in legal_spreads:
            if to_id(nat) == pref_id:
                return pts, nat
        # Keep the sheet's declared nature paired with the top CBD spread for that species.
        return legal_spreads[0][0], preferred_nature
    return legal_spreads[0]


def _build_cbd_mon_block(
    sid: str,
    entry: dict[str, Any],
    dex: dict[str, dict[str, Any]],
    used_items: set[str],
    rng: random.Random,
    variant_idx: int,
) -> tuple[str, str] | None:
    """Build one legal Singles mon block strictly from real Season M-9 in-game spread/item/move data."""
    dex_info = dex.get(to_id(sid))
    if not dex_info:
        return None
    sp_name = str(dex_info.get("name") or sid)
    # Strip Mega forme name if CBD entry was keyed by mega; base species holds mega stone
    if dex_info.get("baseSpecies") and "-Mega" in sp_name:
        base_id = to_id(dex_info["baseSpecies"])
        if base_id in dex:
            dex_info = dex[base_id]
            sp_name = str(dex_info.get("name") or sp_name)

    spreads = [s for s in (entry.get("spreads") or []) if isinstance(s, dict) and isinstance(s.get("points"), dict)]
    raw_natures = [str(n.get("name")).strip() for n in (entry.get("natures") or []) if isinstance(n, dict) and n.get("name")]
    if not spreads:
        return None
    spread = spreads[variant_idx % min(len(spreads), 4)]
    pts = {k: int(v) for k, v in spread["points"].items() if int(v) > 0}
    if sum(pts.values()) > 66 or any(v > 32 for v in pts.values()):
        return None
    nature = str(spread.get("nature") or "").strip()
    if not nature:
        if not raw_natures:
            return None
        nature = raw_natures[variant_idx % min(len(raw_natures), 3)]

    # Pick an unused item from real in-game M-9 Singles items
    raw_items = [x.get("name") for x in (entry.get("items") or []) if isinstance(x, dict) and x.get("name")]
    chosen_item = ""
    item_order = list(raw_items)
    if variant_idx > 0 and len(item_order) > 1:
        rot = variant_idx % min(len(item_order), 4)
        item_order = item_order[rot:] + item_order[:rot]
    for it in item_order:
        it_id = to_id(it)
        if not it_id or it_id in ("none", "noitem"):
            continue
        if it_id not in used_items:
            chosen_item = str(it).strip()
            used_items.add(it_id)
            break

    # Legal base ability
    raw_abs = dex_info.get("abilities")
    legal_abs = list(raw_abs.values()) if isinstance(raw_abs, dict) else (list(raw_abs) if isinstance(raw_abs, list) else [])
    legal_ab_ids = {to_id(a): a for a in legal_abs if a}
    cbd_abs = [x.get("name") for x in (entry.get("abilities") or []) if isinstance(x, dict) and x.get("name")]
    chosen_ab = next((legal_ab_ids[to_id(a)] for a in cbd_abs if to_id(a) in legal_ab_ids), legal_abs[0] if legal_abs else "")

    # Real in-game moves (top 4, slight rotation on later variants)
    raw_moves = [str(x.get("name")).strip() for x in (entry.get("moves") or []) if isinstance(x, dict) and x.get("name")]
    uniq_moves: list[str] = []
    for mv in raw_moves:
        if to_id(mv) not in {to_id(u) for u in uniq_moves}:
            uniq_moves.append(mv)
    if len(uniq_moves) < 4:
        return None
    if variant_idx == 0 or len(uniq_moves) <= 4:
        chosen_moves = uniq_moves[:4]
    else:
        pool = uniq_moves[: min(len(uniq_moves), 7)]
        chosen_moves = list(pool[:3]) + [pool[3 + (variant_idx % (len(pool) - 3))]]

    header = f"{sp_name} @ {chosen_item}" if chosen_item else sp_name
    lines = [header]
    if chosen_ab:
        lines.append(f"Ability: {chosen_ab}")
    lines.append("Level: 50")
    lines.append(format_ev_line(pts))
    lines.append(f"{nature} Nature")
    for mv in chosen_moves[:4]:
        lines.append(f"- {mv}")
    return "\n".join(lines), to_id(sp_name)


def synthesize_m9_singles_teams(
    cbd_species: dict[str, dict[str, Any]],
    dex: dict[str, dict[str, Any]],
    *,
    count: int = 90,
    seed: int = 20261206,
) -> list[dict[str, Any]]:
    """Assemble Regulation M-D Singles teams from real Season M-9 teammate graphs & in-game spreads."""
    rng = random.Random(seed)
    avail = [sid for sid, d in cbd_species.items() if d.get("spreads") and len(d.get("moves") or []) >= 4]
    if len(avail) < 6:
        return []
    newcomer_anchors = [sid for sid in avail if sid in MD_NEWCOMER_SPECIES]
    anchors = newcomer_anchors + [sid for sid in avail if sid not in newcomer_anchors]

    out: list[dict[str, Any]] = []
    seen_fams: set[str] = set()
    attempts = 0
    while len(out) < count and attempts < count * 12:
        attempts += 1
        anchor = anchors[(attempts - 1) % len(anchors)]
        team_sids = [anchor]
        # Walk real Season M-9 teammate graph from anchor & already-picked mons
        for _step in range(25):
            if len(team_sids) >= 6:
                break
            cur = cbd_species.get(rng.choice(team_sids), {})
            mates = []
            for tm in (cur.get("teammates") or []):
                if isinstance(tm, str) and tm.strip():
                    mates.append(to_id(tm))
                elif isinstance(tm, dict):
                    mates.append(to_id(tm.get("showdown_id") or tm.get("name") or ""))
            # Normalize mega teammate ids to base ids in avail
            norm_mates = []
            for m in mates:
                if m in avail and m not in team_sids:
                    norm_mates.append(m)
                else:
                    base_m = re.sub(r"mega[xyz]?$", "", m)
                    if base_m in avail and base_m not in team_sids:
                        norm_mates.append(base_m)
            if norm_mates:
                pick_pool = norm_mates[: min(len(norm_mates), 8)]
                team_sids.append(rng.choice(pick_pool))
            else:
                rem = [s for s in avail if s not in team_sids]
                if not rem:
                    break
                team_sids.append(rng.choice(rem))
        if len(team_sids) != 6:
            continue

        used_items: set[str] = set()
        blocks: list[str] = []
        base_ids: list[str] = []
        ok = True
        for slot_i, sid in enumerate(team_sids):
            built = _build_cbd_mon_block(sid, cbd_species[sid], dex, used_items, rng, (attempts + slot_i) % 4)
            if built is None:
                ok = False
                break
            blk, bsp = built
            if bsp in base_ids:
                ok = False
                break
            blocks.append(blk)
            base_ids.append(bsp)
        if not ok or len(blocks) != 6:
            continue
        fam = family_hash(base_ids)
        if fam in seen_fams:
            continue
        seen_fams.add(fam)
        out.append({
            "source": "cbd_m9_singles_graph",
            "source_id": f"cbd_m9_bss_{len(out)+1:03d}_{anchor}",
            "source_url": "https://championsbattledata.com",
            "pokepaste_url": "",
            "paste_id": "",
            "title": f"Season M9 Singles Teammate Core ({anchor})",
            "raw_export": "\n\n".join(blocks) + "\n",
            "force_ev_source": "cbd_m9_in_game_spreads",
        })
    return out


def _extract_date_from_url(url: str, fallback: str) -> str:
    m = re.search(r"/entry/(\d{4})/(\d{2})/(\d{2})/", url or "")
    if m:
        return f"{m.group(1)}-{m.group(2)}-{m.group(3)}"
    return fallback


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "teams" / f"{REGULATION.slug}_singles")
    ap.add_argument("--manifest", type=Path, default=ROOT / "data" / REGULATION.slug / "md_singles_teams.json")
    ap.add_argument("--split-manifest-out", type=Path, default=ROOT / "data" / REGULATION.slug / "md_singles_split_manifest_v1.json")
    ap.add_argument("--dev-pool-out", type=Path, default=ROOT / "config/selfplay/md_singles_dev_pool_v1.json")
    ap.add_argument("--sealed-final-out", type=Path, default=ROOT / "config/selfplay/md_singles_final_panel_v1.json")
    ap.add_argument("--roster-out", type=Path, default=ROOT / "data" / REGULATION.slug / "md_singles_train_roster_v1.json")
    ap.add_argument("--cache-dir", type=Path, default=ROOT / "build/md_singles_pokepaste_cache")
    ap.add_argument("--cbd-cache", type=Path, default=ROOT / "build/cbd_m9_singles_cache.json")
    ap.add_argument("--m9-synth-count", type=int, default=120)
    ap.add_argument("--dev-panel-size", type=int, default=24)
    ap.add_argument("--sealed-final-size", type=int, default=24)
    ap.add_argument("--refresh-cbd", action="store_true")
    args = ap.parse_args()

    pk = load_pikapro()
    sd_root = showdown_engine_root()
    dex = load_dex_lookup()
    today_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    print("[1/3] Discovering Tox Hatena Blog 2026 Japanese Top-20 BSS Pokepastes...", flush=True)
    tox_cands, tox_meta = discover_tox_2026_singles(args.cache_dir)
    print(f"      Tox BSS: {len(tox_cands)} unique pokepastes from {len(tox_meta['articles'])} articles (errors={len(tox_meta['errors'])})", flush=True)

    local_cands = discover_local_singles()
    print(f"      Local Singles pool: {len(local_cands)} files", flush=True)

    # Identify owner's fixed Singles team and legacy local pool families for historical checkpoint exposure checks
    owner_team_path = ROOT / "teams/singles_bss_team.txt"
    legacy_probe_inputs: list[dict[str, Any]] = []
    if owner_team_path.is_file():
        norm_owner, _, _ = clean_and_enrich_export(owner_team_path.read_text(encoding="utf-8", errors="replace"), dex)
        legacy_probe_inputs.append({"idx": 0, "kind": "owner", "path": "teams/singles_bss_team.txt", "export": norm_owner})
    for li, lc in enumerate(local_cands, start=1):
        norm_lc, _, _ = clean_and_enrich_export(lc["raw_export"], dex)
        legacy_probe_inputs.append({"idx": li, "kind": "legacy_local", "path": lc["source_url"], "export": norm_lc})

    legacy_val = validate_batch_showdown(
        [{"idx": x["idx"], "export": x["export"]} for x in legacy_probe_inputs],
        sd_root,
        FORMAT_ID,
    ) if legacy_probe_inputs else []
    legacy_by_idx = {r["idx"]: r for r in legacy_val}
    owner_family_id: str | None = None
    owner_set_sha: str | None = None
    owner_packed: str | None = None
    legacy_exposed_fams: set[str] = set()
    for item in legacy_probe_inputs:
        rv = legacy_by_idx.get(item["idx"], {})
        if not rv.get("ok"):
            continue
        fam = family_hash(rv["species_ids_sorted"])
        legacy_exposed_fams.add(fam)
        if item["kind"] == "owner":
            owner_family_id = fam
            owner_packed = rv["packed_team"]
            owner_set_sha = hashlib.sha256(rv["packed_team"].encode("utf-8")).hexdigest()

    print("[2/3] Fetching live Season M-9 Champions Battle Data Singles (real in-game spreads)...", flush=True)
    cbd_species, cbd_prov = fetch_cbd_m9_singles_sets(args.cbd_cache, dex, refresh=args.refresh_cbd)
    m9_cands = synthesize_m9_singles_teams(cbd_species, dex, count=args.m9_synth_count)
    print(f"      CBD M-9 Singles teams assembled from real spreads/teammates: {len(m9_cands)}", flush=True)

    all_candidates = tox_cands + local_cands + m9_cands

    print(f"[3/3] Validating {len(all_candidates)} Singles candidates on Showdown ({FORMAT_ID}) + pikapro {pk.__version__}...", flush=True)
    batch_inputs = []
    enriched_meta = []
    for idx, cand in enumerate(all_candidates):
        norm_export, ev_source, exact_ev_mons = clean_and_enrich_export(cand["raw_export"], dex)
        if cand.get("force_ev_source"):
            ev_source = str(cand["force_ev_source"])
        batch_inputs.append({"idx": idx, "export": norm_export})
        enriched_meta.append((norm_export, ev_source, exact_ev_mons))

    val_results = validate_batch_showdown(batch_inputs, sd_root, FORMAT_ID)
    res_by_idx = {r["idx"]: r for r in val_results}

    # Strict priority: published exact_pokepaste > partial_sp_completed > cbd_m9_in_game_spreads > ots_nature_sp
    ev_rank = {"exact_pokepaste": 0, "partial_sp_completed": 1, "cbd_m9_in_game_spreads": 2, "ots_nature_sp": 3}
    order = sorted(
        range(len(all_candidates)),
        key=lambda i: (ev_rank.get(enriched_meta[i][1], 9), -enriched_meta[i][2], i),
    )

    valid_teams: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    excluded_owner_overlap: list[dict[str, Any]] = []
    seen_packed: set[str] = set()
    dupes = 0

    for i in order:
        cand = all_candidates[i]
        norm_export, ev_source, exact_ev_mons = enriched_meta[i]
        res = res_by_idx[i]
        if not res["ok"]:
            rejected.append({"source": cand["source"], "source_id": cand["source_id"], "problems": res["problems"]})
            continue
        packed = res["packed_team"]
        pk_errs = pk.validate(packed, FORMAT_ID)
        if pk_errs:
            rejected.append({"source": cand["source"], "source_id": cand["source_id"], "problems": [f"pikapro: {e}" for e in pk_errs]})
            continue
        if packed in seen_packed:
            dupes += 1
            continue
        fam = family_hash(res["species_ids_sorted"])
        if owner_family_id is not None and fam == owner_family_id:
            excluded_owner_overlap.append({"source": cand["source"], "source_id": cand["source_id"], "family_id": fam, "reason": "reserved_fixed_owner_team_family"})
            continue
        seen_packed.add(packed)
        highlights_species = sorted(set(res["species_ids_sorted"]) & MD_NEWCOMER_SPECIES)
        highlights_items = sorted(set(res["item_ids"]) & MD_NEWCOMER_ITEMS)
        highlights_moves = sorted(set(res["move_ids"]) & MD_NEWCOMER_MOVES)
        safe_id = re.sub(r"[^a-z0-9_-]+", "_", cand["source_id"].lower()).strip("_")[:48]
        team_id = f"bss_{len(valid_teams)+1:04d}_{safe_id}"
        is_cbd = cand["source"] == "cbd_m9_singles_graph"
        cohort = "cbd_m9_synthetic" if is_cbd else "carryover_legacy_bss"
        set_sha = hashlib.sha256(packed.encode("utf-8")).hexdigest()
        date_str = _extract_date_from_url(cand["source_url"], str(cbd_prov.get("fetched_at", today_iso))[:10] if is_cbd else "2026-legacy")
        spread_prov = (
            "cbd_m9_in_game_spreads" if is_cbd
            else ("published_exact_6of6" if ev_source == "exact_pokepaste" else f"published_partial_{exact_ev_mons}of6")
        )
        valid_teams.append({
            "team_id": team_id,
            "family_id": fam,
            "set_sha256": set_sha,
            "cohort": cohort,
            "source": cand["source"],
            "date": date_str,
            "format_id": FORMAT_ID,
            "source_url": cand["source_url"],
            "pokepaste_url": cand["pokepaste_url"],
            "title": cand["title"],
            "ev_source": ev_source,
            "spread_provenance": spread_prov,
            "moves_provenance": "cbd_m9_top_usage" if is_cbd else "published_pokepaste",
            "exact_ev_mons": exact_ev_mons,
            "legacy_checkpoint_exposure": (
                "possible_or_known_legacy_pool_family" if fam in legacy_exposed_fams else "unseen_by_legacy_local_pool"
            ),
            "species": res["species"],
            "species_ids_sorted": res["species_ids_sorted"],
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

    # Export clean .txt files
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for old in args.out_dir.glob("*.txt"):
        old.unlink()
    for t in valid_teams:
        fname = f"{t['team_id']}.txt"
        (args.out_dir / fname).write_text(t["export"], encoding="utf-8", newline="\n")
        t["file"] = fname

    # Deduplicate reposts/variants by family BEFORE splitting into train / dev / sealed_final
    by_fam: dict[str, dict[str, Any]] = {}
    for t in valid_teams:
        if t["family_id"] not in by_fam:
            by_fam[t["family_id"]] = t

    carry_unseen_fams = [
        fk for fk, t in by_fam.items()
        if t["cohort"] == "carryover_legacy_bss" and t["legacy_checkpoint_exposure"] == "unseen_by_legacy_local_pool"
    ]
    carry_exposed_fams = [
        fk for fk, t in by_fam.items()
        if t["cohort"] == "carryover_legacy_bss" and t["legacy_checkpoint_exposure"] != "unseen_by_legacy_local_pool"
    ]
    cbd_fams = [fk for fk, t in by_fam.items() if t["cohort"] == "cbd_m9_synthetic"]

    rng = random.Random(2026120601)
    rng.shuffle(carry_unseen_fams)
    rng.shuffle(carry_exposed_fams)
    rng.shuffle(cbd_fams)

    # 1. Sealed final panel: ONLY families unseen by legacy checkpoints! (~60% published carryover + ~40% M-9 CBD)
    final_carry_n = min(len(carry_unseen_fams) // 2, int(round(args.sealed_final_size * 0.6)))
    final_cbd_n = min(len(cbd_fams) // 4, args.sealed_final_size - final_carry_n)
    sealed_final_fams = set(carry_unseen_fams[:final_carry_n] + cbd_fams[:final_cbd_n])

    # 2. Dev panel: disjoint from sealed_final (prefer unseen carryover + M-9 CBD so dev evaluates both cohorts)
    rem_carry_unseen = [fk for fk in carry_unseen_fams if fk not in sealed_final_fams]
    rem_cbd = [fk for fk in cbd_fams if fk not in sealed_final_fams]
    dev_carry_n = min(len(rem_carry_unseen) // 2, int(round(args.dev_panel_size * 0.6)))
    dev_cbd_n = min(len(rem_cbd) // 4, args.dev_panel_size - dev_carry_n)
    dev_fams = set(rem_carry_unseen[:dev_carry_n] + rem_cbd[:dev_cbd_n])

    # 3. Train set: all remaining families (strictly disjoint from dev, sealed_final, and fixed owner team)
    reserved_eval_fams = sealed_final_fams | dev_fams
    assert sealed_final_fams.isdisjoint(dev_fams), "LEAK: sealed_final overlaps dev!"
    assert sealed_final_fams.isdisjoint(legacy_exposed_fams), "LEAK: sealed_final contains legacy-exposed family!"

    def _pack_panel_entry(idx_e: int, fk: str) -> dict[str, Any]:
        t = by_fam[fk]
        return {
            "panel_index": idx_e,
            "team_id": t["team_id"],
            "family_id": fk,
            "set_sha256": t["set_sha256"],
            "cohort": t["cohort"],
            "source": t["source"],
            "date": t["date"],
            "ev_source": t["ev_source"],
            "spread_provenance": t["spread_provenance"],
            "moves_provenance": t["moves_provenance"],
            "exact_ev_mons": t["exact_ev_mons"],
            "legacy_checkpoint_exposure": t["legacy_checkpoint_exposure"],
            "species": t["species"],
            "has_md_newcomer": t["has_md_newcomer"],
            "packed_team": t["packed_team"],
            "runtime_team": t["runtime_team"],
            "file": f"teams/{REGULATION.slug}_singles/{t['file']}",
        }

    dev_teams = [_pack_panel_entry(i, fk) for i, fk in enumerate(sorted(dev_fams))]
    final_teams = [_pack_panel_entry(i, fk) for i, fk in enumerate(sorted(sealed_final_fams))]

    dev_payload = {
        "schema": "md-singles-dev-pool-v1",
        "sealed_at_utc": datetime.now(timezone.utc).isoformat(),
        "regulation": REGULATION.code,
        "format_id": FORMAT_ID,
        "showdown_commit": "fa76963dc18f29769c412915476caec2864aff5a",
        "pikapro_version": pk.__version__,
        "split": "dev",
        "team_count": len(dev_teams),
        "unique_families": len(dev_fams),
        "by_cohort": dict(Counter(t["cohort"] for t in dev_teams)),
        "by_legacy_exposure": dict(Counter(t["legacy_checkpoint_exposure"] for t in dev_teams)),
        "teams": dev_teams,
    }
    args.dev_pool_out.parent.mkdir(parents=True, exist_ok=True)
    args.dev_pool_out.write_text(json.dumps(dev_payload, indent=2) + "\n", encoding="utf-8")
    dev_sha = hashlib.sha256(args.dev_pool_out.read_bytes()).hexdigest()

    final_payload = {
        "schema": "md-singles-final-panel-v1",
        "sealed_at_utc": datetime.now(timezone.utc).isoformat(),
        "regulation": REGULATION.code,
        "format_id": FORMAT_ID,
        "showdown_commit": "fa76963dc18f29769c412915476caec2864aff5a",
        "pikapro_version": pk.__version__,
        "split": "sealed_final",
        "sealed_policy": "NEVER_TRAIN_ON_THESE_FAMILIES_PROSPECTIVE_FINAL_CONFIRMATION_ONLY",
        "team_count": len(final_teams),
        "unique_families": len(sealed_final_fams),
        "by_cohort": dict(Counter(t["cohort"] for t in final_teams)),
        "by_legacy_exposure": dict(Counter(t["legacy_checkpoint_exposure"] for t in final_teams)),
        "teams": final_teams,
    }
    args.sealed_final_out.parent.mkdir(parents=True, exist_ok=True)
    args.sealed_final_out.write_text(json.dumps(final_payload, indent=2) + "\n", encoding="utf-8")
    final_sha = hashlib.sha256(args.sealed_final_out.read_bytes()).hexdigest()

    # Build strictly family-disjoint Singles training roster keeping cohorts separated
    train_carry_packed: list[str] = []
    train_carry_ids: list[str] = []
    train_cbd_packed: list[str] = []
    train_cbd_ids: list[str] = []
    train_meta: list[dict[str, Any]] = []
    train_fams: set[str] = set()

    for t in valid_teams:
        if t["family_id"] in reserved_eval_fams:
            continue
        train_fams.add(t["family_id"])
        meta_row = {
            "team_id": t["team_id"],
            "family_id": t["family_id"],
            "set_sha256": t["set_sha256"],
            "cohort": t["cohort"],
            "source": t["source"],
            "spread_provenance": t["spread_provenance"],
            "exact_ev_mons": t["exact_ev_mons"],
            "legacy_checkpoint_exposure": t["legacy_checkpoint_exposure"],
        }
        if t["cohort"] == "carryover_legacy_bss":
            train_carry_packed.append(t["packed_team"])
            train_carry_ids.append(t["team_id"])
            train_meta.append(meta_row)
        else:
            train_cbd_packed.append(t["packed_team"])
            train_cbd_ids.append(t["team_id"])
            train_meta.append(meta_row)

    # Ensure metadata order matches combined packed order (carryover first, then cbd_m9_synthetic)
    carry_meta = [m for m in train_meta if m["cohort"] == "carryover_legacy_bss"]
    cbd_meta = [m for m in train_meta if m["cohort"] == "cbd_m9_synthetic"]
    combined = train_carry_packed + train_cbd_packed
    combined_meta = carry_meta + cbd_meta
    carry_indices = list(range(len(train_carry_packed)))
    cbd_indices = list(range(len(train_carry_packed), len(combined)))

    assert train_fams.isdisjoint(dev_fams), "LEAK: Singles train overlaps dev!"
    assert train_fams.isdisjoint(sealed_final_fams), "LEAK: Singles train overlaps sealed_final!"
    if owner_family_id is not None:
        assert owner_family_id not in train_fams and owner_family_id not in dev_fams and owner_family_id not in sealed_final_fams

    roster_payload = {
        "schema": "md-singles-train-roster-v1",
        "regulation": REGULATION.code,
        "format_id": FORMAT_ID,
        "showdown_commit": "fa76963dc18f29769c412915476caec2864aff5a",
        "pikapro_version": pk.__version__,
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "teams": len(combined),
        "families": len(train_fams),
        "carryover_exact_count": len(train_carry_packed),
        "cbd_m9_synthetic_count": len(train_cbd_packed),
        "dev_pool_sha256": dev_sha,
        "sealed_final_panel_sha256": final_sha,
        "carryover_exact_indices": carry_indices,
        "cbd_m9_synthetic_indices": cbd_indices,
        "team_ids": train_carry_ids + train_cbd_ids,
        "team_metadata": combined_meta,
        "packed_teams": combined,
    }
    args.roster_out.parent.mkdir(parents=True, exist_ok=True)
    args.roster_out.write_text(json.dumps(roster_payload, indent=2) + "\n", encoding="utf-8")
    roster_sha = hashlib.sha256(args.roster_out.read_bytes()).hexdigest()

    split_manifest = {
        "schema": "md-singles-split-manifest-v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "regulation": REGULATION.code,
        "format_id": FORMAT_ID,
        "showdown_commit": "fa76963dc18f29769c412915476caec2864aff5a",
        "pikapro_version": pk.__version__,
        "provenance_note": (
            "Regulation M-D (Season M-9) launched Dec 2, 2026; published human Top-20 BSS pastes on "
            "tox.hatenablog.com currently cover through Season M-7 (Reg M-C) and are labeled "
            "carryover_legacy_bss. Season M-9 in-game spreads and teammate graphs from "
            "championsbattledata.com are kept in the separately labeled cbd_m9_synthetic cohort "
            "until human Season M-9/M-D Top-20 BSS pastes are published."
        ),
        "fixed_owner_team_reserved": {
            "path": "teams/singles_bss_team.txt",
            "family_id": owner_family_id,
            "set_sha256": owner_set_sha,
            "excluded_from_train_dev_final": True,
        },
        "legacy_checkpoint_exposure_audit": {
            "legacy_local_pool_families_checked": len(legacy_exposed_fams),
            "sealed_final_legacy_exposed_count": sum(
                1 for t in final_teams if t["legacy_checkpoint_exposure"] != "unseen_by_legacy_local_pool"
            ),
            "dev_legacy_exposed_count": sum(
                1 for t in dev_teams if t["legacy_checkpoint_exposure"] != "unseen_by_legacy_local_pool"
            ),
            "train_legacy_exposed_count": sum(
                1 for m in combined_meta if m["legacy_checkpoint_exposure"] != "unseen_by_legacy_local_pool"
            ),
        },
        "splits": {
            "train": {
                "path": args.roster_out.relative_to(ROOT).as_posix(),
                "sha256": roster_sha,
                "teams": len(combined),
                "families": len(train_fams),
                "by_cohort": {
                    "carryover_legacy_bss": len(train_carry_packed),
                    "cbd_m9_synthetic": len(train_cbd_packed),
                },
            },
            "dev": {
                "path": args.dev_pool_out.relative_to(ROOT).as_posix(),
                "sha256": dev_sha,
                "teams": len(dev_teams),
                "families": len(dev_fams),
                "by_cohort": dev_payload["by_cohort"],
            },
            "sealed_final": {
                "path": args.sealed_final_out.relative_to(ROOT).as_posix(),
                "sha256": final_sha,
                "teams": len(final_teams),
                "families": len(sealed_final_fams),
                "by_cohort": final_payload["by_cohort"],
            },
        },
        "disjointness_verified": {
            "train_vs_dev": True,
            "train_vs_sealed_final": True,
            "dev_vs_sealed_final": True,
            "all_vs_fixed_owner_team": True,
        },
        "exclusions": {
            "exact_duplicates_dropped": dupes,
            "rejected_count": len(rejected),
            "excluded_owner_family_overlap": excluded_owner_overlap,
            "rejection_reasons_top": Counter(
                (r["problems"][0] if r.get("problems") else "unknown") for r in rejected
            ).most_common(10),
        },
    }
    args.split_manifest_out.parent.mkdir(parents=True, exist_ok=True)
    args.split_manifest_out.write_text(json.dumps(split_manifest, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "schema": "md-singles-teams-v2",
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "regulation": REGULATION.code,
        "format_id": FORMAT_ID,
        "pikapro_version": pk.__version__,
        "valid_unique_teams": len(valid_teams),
        "unique_families": len(by_fam),
        "exact_duplicates_dropped": dupes,
        "rejected_count": len(rejected),
        "by_cohort": dict(Counter(t["cohort"] for t in valid_teams)),
        "by_source": dict(Counter(t["source"] for t in valid_teams)),
        "by_ev_source": dict(Counter(t["ev_source"] for t in valid_teams)),
        "teams_with_md_newcomers": sum(1 for t in valid_teams if t["has_md_newcomer"]),
        "cbd_provenance": cbd_prov,
        "tox_report": tox_meta,
        "split_manifest": args.split_manifest_out.relative_to(ROOT).as_posix(),
        "teams": [{k: v for k, v in t.items() if k != "export"} for t in valid_teams],
        "rejected": rejected,
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "valid_unique_singles_teams": len(valid_teams),
                "unique_families": len(by_fam),
                "rejected": len(rejected),
                "by_cohort": manifest["by_cohort"],
                "by_ev_source": manifest["by_ev_source"],
                "teams_with_md_newcomers": manifest["teams_with_md_newcomers"],
                "splits": split_manifest["splits"],
                "legacy_checkpoint_exposure_audit": split_manifest["legacy_checkpoint_exposure_audit"],
            },
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
