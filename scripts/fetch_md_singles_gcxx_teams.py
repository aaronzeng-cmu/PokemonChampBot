"""Fetch player Champions Singles teams from champions.gcxxblog.com (ポケモンチャンピオンズ構築DB) for training.

The site transcribes players' published teams (videos, articles, X, Twitch) into one page per build with
the full six sets: item, ability, nature, stat points, four moves, plus the team ID, regulation tag and
the original source. This script:

  - walks the Singles listing (``/format/シングル/page/N/``) and fetches every build page;
  - maps Japanese names to Showdown names with the PokeAPI table used by the human-panel fetcher
    (``scripts/fetch_md_singles_human_panel.py``); a Mega's listed post-Mega ability is replaced by
    the base form's first ability, as the team sheet needs;
  - validates every team on pinned Showdown ``TeamValidator(REGULATION.singles_format)`` and
    ``pikapro.validate``, so teams from older regulations are kept only if they are legal now;
  - writes ``teams/<slug>_singles_gcxx/*.txt`` and ``data/<slug>/md_singles_gcxx_teams.json`` with
    per-team provenance (build URL, original source, regulation tag, team ID, publish date).

Permission check (Dec 7, 2026): robots.txt allows ``/build/`` and the listing pages; the site has no
terms against automated access or reuse (the privacy page states it is link-free) and cites its own
sources. Requests are spaced ``--delay`` s apart and cached in ``build/gcxx_cache/`` (git-ignored).
Roster assembly (family disjointness from the evaluation panels) is ``scripts/build_md_singles_roster_v2.py``.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION  # noqa: E402
from scripts.fetch_md_competitive_teams import (  # noqa: E402
    DEX_JSON,
    _ssl_ctx,
    family_hash,
    load_dex_lookup,
    to_id,
    validate_batch_showdown,
)
from scripts.fetch_md_singles_human_panel import (  # noqa: E402
    NATURES_JA,
    _ability_name,
    _lookup_tables,
    _norm,
    _species,
    to_export,
)
from src.doubles.selfplay.common import showdown_engine_root  # noqa: E402
from src.doubles.selfplay.pikapro_env import load_pikapro  # noqa: E402

FORMAT_ID = REGULATION.singles_format
BASE = "https://champions.gcxxblog.com"
SINGLES_LISTING = f"{BASE}/format/{urllib.parse.quote('シングル')}/"
USER_AGENT = "Mozilla/5.0 (PokemonChampBot team fetcher)"
CACHE = ROOT / "build/gcxx_cache"
OUT_TEAMS = ROOT / f"teams/{REGULATION.slug}_singles_gcxx"
OUT_JSON = ROOT / f"data/{REGULATION.slug}/md_singles_gcxx_teams.json"
STAT_KEYS = {"HP": "HP", "攻撃": "Atk", "防御": "Def", "特攻": "SpA", "特防": "SpD", "素早さ": "Spe", "素早": "Spe"}
LETTER_STATS = {"H": "HP", "A": "Atk", "B": "Def", "C": "SpA", "D": "SpD", "S": "Spe"}
SIX_ORDER = ("HP", "Atk", "Def", "SpA", "SpD", "Spe")
MEGA_STONE_RE = re.compile(r"ite(?: [XYZ])?$")
REGIONAL_PREFIXES = {"アローラ": "Alola", "ガラル": "Galar", "ヒスイ": "Hisui"}
# Nature from its raised and lowered stat, as pages print it when the name is not shown (攻撃↑・特攻↓).
NATURE_BY_MODS = {
    ("Atk", "Def"): "Lonely", ("Atk", "SpA"): "Adamant", ("Atk", "SpD"): "Naughty", ("Atk", "Spe"): "Brave",
    ("Def", "Atk"): "Bold", ("Def", "SpA"): "Impish", ("Def", "SpD"): "Lax", ("Def", "Spe"): "Relaxed",
    ("SpA", "Atk"): "Modest", ("SpA", "Def"): "Mild", ("SpA", "SpD"): "Rash", ("SpA", "Spe"): "Quiet",
    ("SpD", "Atk"): "Calm", ("SpD", "Def"): "Gentle", ("SpD", "SpA"): "Careful", ("SpD", "Spe"): "Sassy",
    ("Spe", "Atk"): "Timid", ("Spe", "Def"): "Hasty", ("Spe", "SpA"): "Jolly", ("Spe", "SpD"): "Naive",
}
_STAT_JA = r"(攻撃|防御|特攻|特防|素早さ|素早)"


def _get(url: str, cache_name: str, delay: float, refresh: bool) -> str:
    path = CACHE / cache_name
    if path.exists() and not refresh:
        return path.read_text(encoding="utf-8")
    time.sleep(delay)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, context=_ssl_ctx(), timeout=30) as resp:
        text = resp.read().decode(resp.headers.get_content_charset() or "utf-8", errors="replace")
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return text


def _text(fragment: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", fragment))).strip()


def listing_build_urls(page: str) -> list[str]:
    urls = re.findall(r'href="(https://champions\.gcxxblog\.com/build/[^"#?]+/)"', page)
    return list(dict.fromkeys(urls))


def _nature(value: str) -> str | None:
    """A nature name, or the nature implied by an explicit raised/lowered stat pair (攻撃↑・特攻↓)."""
    text = _norm(value)
    name = re.sub(r"\(.*?\)", "", text).replace("相当", "").strip()
    if name in NATURES_JA:
        return NATURES_JA[name]
    up = re.findall(_STAT_JA + r"(?:↑|上昇)", text)
    down = re.findall(_STAT_JA + r"(?:↓|下降)", text)
    if len(up) == 1 and len(down) == 1:
        return NATURE_BY_MODS.get((STAT_KEYS[up[0]], STAT_KEYS[down[0]]))
    return None


def _spread(value: str) -> dict[str, int]:
    """Stat points from 'HP31 / 攻撃32 / ...', 'H2・A32・S32' or six bare numbers in HP/Atk/Def/SpA/SpD/Spe order."""
    text = _norm(value)
    evs = {STAT_KEYS[k]: int(v) for k, v in re.findall(r"(HP|攻撃|防御|特攻|特防|素早さ|素早)[:：]?(\d+)", text)}
    if evs:
        return evs
    letters = re.findall(r"(?<![A-Za-z])([HABCDS])(\d+)", text)
    if letters and re.fullmatch(r"(?:[HABCDS]\d+[・/,、]?)+", text):
        return {LETTER_STATS[k]: int(v) for k, v in letters}
    nums = re.fullmatch(r"(\d+)/(\d+)/(\d+)/(\d+)/(\d+)/(\d+)", text)
    if nums:
        return {k: int(v) for k, v in zip(SIX_ORDER, nums.groups()) if int(v) > 0}
    return {}


def _ability(value: str, tables) -> str | None:
    """An ability name; 'いかく（メガシンカ前）' and 'いかく→かたやぶり' give the pre-Mega ability."""
    for cand in (value, re.sub(r"[（(].*?[）)]", "", value), re.split(r"[→⇒]", value)[0]):
        if _norm(cand) in tables["abilities"]:
            return tables["abilities"][_norm(cand)]
    return None


def _species_name(name_ja: str, tables, dex: dict) -> str:
    """Species, also for the prefix spelling of regional forms (アローラキュウコン -> Ninetales-Alola)."""
    try:
        return _species(name_ja, tables)
    except KeyError:
        for prefix, region in REGIONAL_PREFIXES.items():
            if _norm(name_ja).startswith(prefix):
                name = f"{_species(_norm(name_ja)[len(prefix):], tables)}-{region}"
                if to_id(name) in dex:
                    return name
        raise


def _mega_stone_table(tables) -> dict[str, str]:
    """Japanese Mega Stone names missing from the PokeAPI table (Champions additions) -> Showdown item names.

    '<species>ナイト[XYZ]' is matched to the species whose Japanese name starts with the stem, then to the
    Showdown item that shares the longest prefix with that species' id and has the same X/Y/Z suffix.
    """
    items = json.loads(DEX_JSON.read_text(encoding="utf-8"))["items"]
    stones = {iid: name for iid, name in items.items() if MEGA_STONE_RE.search(name)}
    return {"_stones": stones}


def _item(value: str, tables, stone_table: dict) -> str | None:
    if _norm(value) in tables["items"]:
        return tables["items"][_norm(value)]
    m = re.fullmatch(r"(.+?)ナイト([XYZ]?)", _norm(value))
    if not m:
        return None
    stem, letter = m.group(1), m.group(2).lower()
    species = [en for ja, en in tables["species"].items() if ja.startswith(stem)]
    if len(species) != 1:
        return None
    sid = to_id(species[0])
    best, best_len = None, 0
    for iid, name in stone_table["_stones"].items():
        if letter and not iid.endswith(letter):
            continue
        if not letter and iid[-1] in "xyz" and not iid.endswith("ite"):
            continue
        k = next((i for i, (a, b) in enumerate(zip(sid, iid)) if a != b), min(len(sid), len(iid)))
        if k > best_len:
            best, best_len = name, k
    return best if best_len >= 4 else None


def parse_build(page: str, tables, dex: dict | None = None, stone_table: dict | None = None) -> dict:
    """One gcxxblog build page -> six English sets plus the page's summary and provenance."""
    dex = dex or {}
    stone_table = stone_table or {"_stones": {}}
    title_m = re.search(r"<h1[^>]*>(.*?)</h1>", page, re.S)
    summary = {}
    sm = re.search(r'<dl class="build-summary">(.*?)</dl>', page, re.S)
    if sm:
        summary = {_text(k): _text(v) for k, v in re.findall(r"<dt>(.*?)</dt>\s*<dd>(.*?)</dd>", sm.group(1), re.S)}
    published = re.search(r'"datePublished":"([^"]+)"', page)
    based_on = re.search(r'"isBasedOn":"([^"]+)"', page)
    sets, unmapped = [], []
    for block in re.findall(r'<section class="member-card">(.*?)</section>', page, re.S):
        h3 = re.search(r"<h3[^>]*>(.*?)</h3>", block, re.S)
        name_ja = _text(h3.group(1)) if h3 else ""
        fields = {_text(k): _text(v) for k, v in re.findall(r"<dt>(.*?)</dt>\s*<dd>(.*?)</dd>", block, re.S)}
        mon: dict = {"name_ja": name_ja}
        try:
            mon["species"] = _species_name(name_ja, tables, dex)
        except KeyError as exc:
            unmapped.append(str(exc))
        for key, label, parse in (("item", "持ち物", lambda v: _item(v, tables, stone_table)),
                                  ("ability", "特性", lambda v: _ability(v, tables))):
            value = fields.get(label, "")
            if value and value not in ("なし", "-"):
                parsed = parse(value)
                if parsed:
                    mon[key] = parsed
                else:
                    unmapped.append(f"{key} {value!r}")
        if fields.get("性格"):
            nature = _nature(fields["性格"])
            if nature:
                mon["nature"] = nature
            else:
                unmapped.append(f"nature {fields['性格']!r}")
        evs = _spread(fields.get("育成", ""))
        if not evs:
            unmapped.append(f"spread {fields.get('育成', '')!r}")
        mon["evs"] = evs
        mon["moves"] = []
        for mv in [m for m in re.split(r"\s*[/／]\s*", fields.get("技", "")) if m]:
            if _norm(mv) in tables["moves"]:
                mon["moves"].append(tables["moves"][_norm(mv)])
            else:
                unmapped.append(f"move {mv!r}")
        # Some pages list a Mega's own ability; the team sheet needs a base-form ability.
        legal = dex.get(to_id(mon.get("species", "")), {}).get("abilities") or []
        if (mon.get("ability") and legal and to_id(mon["ability"]) not in [to_id(a) for a in legal]
                and MEGA_STONE_RE.search(mon.get("item", ""))):
            mon["mega_ability_listed"] = mon["ability"]
            mon["ability"] = _ability_name(to_id(legal[0]), tables)
        sets.append(mon)
    return {
        "title": _text(title_m.group(1)) if title_m else "",
        "format": summary.get("対戦形式", ""),
        "regulation_tag": summary.get("レギュレーション", ""),
        "season_tag": summary.get("シーズン", ""),
        "team_code": summary.get("チームID", ""),
        "date": published.group(1)[:10] if published else "",
        "based_on": based_on.group(1) if based_on else "",
        "sets": sets,
        "unmapped": unmapped,
    }


def main() -> int:
    global OUT_JSON, OUT_TEAMS
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--max-pages", type=int, default=30)
    ap.add_argument("--delay", type=float, default=1.5)
    ap.add_argument("--refresh", action="store_true", help="re-download pages instead of using the cache")
    ap.add_argument("--out-json", type=Path, default=None, help=f"default: {OUT_JSON.relative_to(ROOT)}")
    ap.add_argument("--out-teams", type=Path, default=None,
                    help=f"default: {OUT_TEAMS.relative_to(ROOT)} (a roster built from it reads these files)")
    args = ap.parse_args()
    OUT_JSON = (args.out_json or OUT_JSON).resolve()
    OUT_TEAMS = (args.out_teams or OUT_TEAMS).resolve()

    tables = _lookup_tables()
    dex = load_dex_lookup()
    stone_table = _mega_stone_table(tables)
    urls: list[str] = []
    for page_no in range(1, args.max_pages + 1):
        url = SINGLES_LISTING + (f"page/{page_no}/" if page_no > 1 else "")
        try:
            # Listing pages change daily; always refetch them, cache only the build pages.
            listing = _get(url, f"singles_list_p{page_no}.html", args.delay, refresh=True)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                break
            raise
        found = [u for u in listing_build_urls(listing) if u not in urls]
        if not found:
            break
        urls.extend(found)
    print(f"[gcxx] {len(urls)} Singles build pages", flush=True)

    builds, inputs = [], []
    for url in urls:
        slug = url.rstrip("/").rsplit("/", 1)[-1]
        page = _get(url, f"build_{urllib.parse.unquote(slug)}.html", args.delay, args.refresh)
        build = parse_build(page, tables, dex, stone_table)
        build.update(slug=urllib.parse.unquote(slug), source_url=url)
        builds.append(build)
        if build["format"] == "シングル" and len(build["sets"]) == 6 and not build["unmapped"]:
            inputs.append({"idx": len(builds) - 1, "export": to_export(build["sets"])})

    results = {r["idx"]: r for r in validate_batch_showdown(inputs, showdown_engine_root(), FORMAT_ID)} if inputs else {}
    exports = {x["idx"]: x["export"] for x in inputs}
    pk = load_pikapro()
    teams, rejected, seen = [], [], set()
    OUT_TEAMS.mkdir(parents=True, exist_ok=True)
    for stale in OUT_TEAMS.glob("gcxx_*.txt"):
        stale.unlink()
    for i, build in enumerate(builds):
        res = results.get(i)
        reason = None
        if build["format"] != "シングル":
            reason = [f"format {build['format']!r}"]
        elif len(build["sets"]) != 6:
            reason = [f"parsed {len(build['sets'])} sets"]
        elif build["unmapped"]:
            reason = [f"unmapped {u}" for u in build["unmapped"]]
        elif res is None or not res["ok"]:
            reason = res["problems"] if res else ["not validated"]
        else:
            pk_errs = pk.validate(res["packed_team"], FORMAT_ID)
            if pk_errs:
                reason = [f"pikapro: {e}" for e in pk_errs]
        if reason is None and res["packed_team"] in seen:
            reason = ["exact duplicate"]
        if reason is not None:
            rejected.append({"source_url": build["source_url"], "regulation_tag": build["regulation_tag"],
                             "problems": reason})
            continue
        seen.add(res["packed_team"])
        team_id = f"gcxx_{len(teams) + 1:03d}_{re.sub(r'[^a-z0-9-]+', '-', build['slug'].lower())[:48].strip('-')}"
        (OUT_TEAMS / f"{team_id}.txt").write_text(exports[i], encoding="utf-8", newline="\n")
        is_current = build["regulation_tag"] == REGULATION.display
        teams.append({
            "team_id": team_id,
            "family_id": family_hash(res["species_ids_sorted"]),
            "set_sha256": hashlib.sha256(res["packed_team"].encode("utf-8")).hexdigest(),
            "cohort": "gcxx_md_human" if is_current else "gcxx_legacy_human",
            "source": "gcxxblog_build_db",
            "source_url": build["source_url"],
            "based_on": build["based_on"],
            "regulation_tag": build["regulation_tag"],
            "season_tag": build["season_tag"],
            "team_code": build["team_code"],
            "date": build["date"],
            "title": build["title"],
            "spread_provenance": "published_exact_6of6",
            "mega_ability_listed": {m["species"]: m["mega_ability_listed"] for m in build["sets"] if m.get("mega_ability_listed")},
            "species": res["species"],
            "species_ids_sorted": res["species_ids_sorted"],
            "packed_team": res["packed_team"],
            "file": f"teams/{OUT_TEAMS.name}/{team_id}.txt",
        })

    payload = {
        "schema": "md-singles-gcxx-teams-v1",
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "regulation": REGULATION.code,
        "format_id": FORMAT_ID,
        "source": SINGLES_LISTING,
        "permission_check": ("2026-12-07: robots.txt allows /build/ and listing pages; no terms against automated "
                             "access or reuse; the site credits each build's original source (based_on)."),
        "usage": "training (family-disjoint from evaluation panels via scripts/build_md_singles_roster_v2.py)",
        "builds_seen": len(builds),
        "team_count": len(teams),
        "by_cohort": dict(Counter(t["cohort"] for t in teams)),
        "by_regulation_tag": dict(Counter(t["regulation_tag"] for t in teams)),
        "rejected_count": len(rejected),
        "rejection_reasons_top": Counter(r["problems"][0] for r in rejected).most_common(12),
        "rejected": rejected,
        "teams": teams,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[gcxx] {len(teams)} valid teams {payload['by_cohort']} -> {OUT_JSON.relative_to(ROOT)}; "
          f"{len(rejected)} rejected", flush=True)
    for reason, n in payload["rejection_reasons_top"]:
        print(f"  {n:3d} x {reason}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
