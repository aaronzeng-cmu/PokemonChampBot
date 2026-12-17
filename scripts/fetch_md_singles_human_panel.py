"""Fetch human Regulation M-D Champions Singles teams from the yakkun.com party board (evaluation only).

The ポケモン徹底攻略 party board lists player-posted Champions Singles teams per season with full sets
(item, nature, ability, stat points, moves). This builds a prospective evaluation panel from the
current ranked season of ``REGULATION`` (Season M-9 for M-D):

  - parses each post's six sets, maps Japanese names to English with the PokeAPI table in
    ``src/battle_helper/resources/localization/names_ja.json`` (natures, Mega names and form
    names are mapped here);
  - validates every team on pinned Showdown ``TeamValidator(REGULATION.singles_format)`` and
    ``pikapro.validate``;
  - drops exact duplicates and teams whose species family is already in the v1 Singles split;
  - writes ``teams/reg_md_singles_human/*.txt`` and ``config/selfplay/md_singles_human_panel_v1.json``
    (same team schema as ``md_singles_dev_pool_v1.json``).

yakkun.com's robots.txt carries ``Content-Signal: ai-train=no``. These teams are therefore
**evaluation only**: never add them to a training roster. The panel records that restriction.
Raw pages are cached in ``build/yakkun_cache/`` (git-ignored); requests are spaced ``--delay`` s apart.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import sys
import time
import unicodedata
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION  # noqa: E402
from scripts.fetch_md_competitive_teams import (  # noqa: E402
    _ssl_ctx,
    family_hash,
    load_dex_lookup,
    to_id,
    validate_batch_showdown,
)
from src.doubles.selfplay.common import showdown_engine_root  # noqa: E402
from src.doubles.selfplay.pikapro_env import load_pikapro  # noqa: E402

FORMAT_ID = REGULATION.singles_format
BASE = "https://yakkun.com"
USER_AGENT = "Mozilla/5.0 (PokemonChampBot team fetcher; evaluation use)"
NAMES_JA = ROOT / "src/battle_helper/resources/localization/names_ja.json"
SPLIT_MANIFEST = ROOT / f"data/{REGULATION.slug}/md_singles_split_manifest_v1.json"
OUT_TEAMS = ROOT / f"teams/{REGULATION.slug}_singles_human"
OUT_PANEL = ROOT / "config/selfplay/md_singles_human_panel_v1.json"
CACHE = ROOT / "build/yakkun_cache"

NATURES_JA = {
    "がんばりや": "Hardy", "さみしがり": "Lonely", "ゆうかん": "Brave", "いじっぱり": "Adamant",
    "やんちゃ": "Naughty", "ずぶとい": "Bold", "すなお": "Docile", "のんき": "Relaxed",
    "わんぱく": "Impish", "のうてんき": "Lax", "おくびょう": "Timid", "せっかち": "Hasty",
    "まじめ": "Serious", "ようき": "Jolly", "むじゃき": "Naive", "ひかえめ": "Modest",
    "おっとり": "Mild", "れいせい": "Quiet", "てれや": "Bashful", "うっかりや": "Rash",
    "おだやか": "Calm", "おとなしい": "Gentle", "なまいき": "Sassy", "しんちょう": "Careful",
    "きまぐれ": "Quirky",
}
STATS_JA = {"HP": "HP", "攻撃": "Atk", "防御": "Def", "特攻": "SpA", "特防": "SpD", "素早": "Spe"}
# Form names as the board prints them (base name + parenthesised form) -> Showdown species.
FORMS_JA = {
    "ロトム(ウォッシュ)": "Rotom-Wash", "ロトム(ヒート)": "Rotom-Heat", "ロトム(フロスト)": "Rotom-Frost",
    "ロトム(スピン)": "Rotom-Fan", "ロトム(カット)": "Rotom-Mow", "ウォッシュロトム": "Rotom-Wash",
    "ヒートロトム": "Rotom-Heat", "フロストロトム": "Rotom-Frost", "スピンロトム": "Rotom-Fan",
    "カットロトム": "Rotom-Mow", "フラエッテ(えいえんのはな)": "Floette-Eternal",
    "ギルガルド(シールドフォルム)": "Aegislash", "ギルガルド": "Aegislash",
    "イダイトウ(オスのすがた)": "Basculegion", "イダイトウ(メスのすがた)": "Basculegion-F",
    "イダイトウ(オス)": "Basculegion", "イダイトウ(メス)": "Basculegion-F",
    "ニャオニクス(オスのすがた)": "Meowstic", "ニャオニクス(メスのすがた)": "Meowstic-F",
    "ルガルガン(まひるのすがた)": "Lycanroc", "ルガルガン(まよなかのすがた)": "Lycanroc-Midnight",
    "ルガルガン(たそがれのすがた)": "Lycanroc-Dusk", "ケンタロス(パルデアのすがた)": "Tauros-Paldea-Combat",
    "ウインディ(ヒスイのすがた)": "Arcanine-Hisui", "ヌメルゴン(ヒスイのすがた)": "Goodra-Hisui",
    "ジュナイパー(ヒスイのすがた)": "Decidueye-Hisui", "バクフーン(ヒスイのすがた)": "Typhlosion-Hisui",
    "ダイケンキ(ヒスイのすがた)": "Samurott-Hisui", "ゾロアーク(ヒスイのすがた)": "Zoroark-Hisui",
    "ライチュウ(アローラのすがた)": "Raichu-Alola", "キュウコン(アローラのすがた)": "Ninetales-Alola",
    "ガラガラ(アローラのすがた)": "Marowak-Alola", "ヤドラン(ガラルのすがた)": "Slowbro-Galar",
    "ヤドキング(ガラルのすがた)": "Slowking-Galar", "マタドガス(ガラルのすがた)": "Weezing-Galar",
    "ウーラオス(いちげきのかた)": "Urshifu", "ウーラオス(れんげきのかた)": "Urshifu-Rapid-Strike",
    "ミミッキュ(ばけたすがた)": "Mimikyu", "イルカマン(ナイーブフォルム)": "Palafin",
}


def _get(url: str, cache_name: str, delay: float, refresh: bool) -> str:
    path = CACHE / cache_name
    if path.exists() and not refresh:
        return path.read_text(encoding="utf-8")
    time.sleep(delay)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, context=_ssl_ctx(), timeout=30) as resp:
        raw = resp.read()
        charset = resp.headers.get_content_charset()
    if not charset:
        meta = re.search(rb'charset=["\']?([A-Za-z0-9_-]+)', raw[:4096])
        charset = meta.group(1).decode("ascii") if meta else "utf-8"
    text = raw.decode(charset, errors="replace")  # the board serves EUC-JP
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return text


def _text(fragment: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", fragment)).strip()


def _norm(text: str) -> str:
    """NFKC (the table spells digits full-width: １０まんボルト) without spaces."""
    return unicodedata.normalize("NFKC", text).replace(" ", "")


# Species whose female form is a separate Showdown species; other ♂/♀ marks are cosmetic.
FEMALE_FORMS = {"Indeedee": "Indeedee-F", "Basculegion": "Basculegion-F", "Meowstic": "Meowstic-F",
                "Oinkologne": "Oinkologne-F"}


def _lookup_tables() -> dict[str, dict[str, str]]:
    raw = json.loads(NAMES_JA.read_text(encoding="utf-8"))
    tables = {}
    for kind in ("species", "moves", "abilities", "items"):
        rev: dict[str, str] = {}
        for en, ja in raw[kind].items():
            rev.setdefault(_norm(ja), en)
        tables[kind] = rev
    return tables


def _species(name_ja: str, tables) -> str:
    name = _norm(name_ja)
    if name.endswith(("♂", "♀")):
        base = _species(name[:-1], tables)
        return FEMALE_FORMS.get(base, base) if name.endswith("♀") else base
    if name in FORMS_JA:
        return FORMS_JA[name]
    if name.startswith("メガ") and name not in tables["species"]:
        base = re.sub(r"[XYＸＹ]$", "", name[2:])
        return _species(base, tables)
    base = re.sub(r"\(.*\)$", "", name)
    if base in tables["species"]:
        en = tables["species"][base]
        return "Floette-Eternal" if en == "Floette" else en  # the only Floette legal in Champions
    raise KeyError(f"species {name_ja!r}")


def _ability_name(ability_id: str, tables) -> str:
    for en in tables["abilities"].values():
        if to_id(en) == ability_id:
            return en
    return ability_id


def parse_post(page: str, tables, dex: dict | None = None) -> dict:
    title_m = re.search(r"<h1[^>]*>(.*?)</h1>", page, re.S) or re.search(r"<title>(.*?)</title>", page, re.S)
    date_m = re.search(r"(20\d{2})/(\d{1,2})/(\d{1,2})\D{0,12}\d{1,2}:\d{2}", page)
    blocks = re.findall(r'<ul class="pokemon_list" id="pokemon-\d+">(.*?)</ul>', page, re.S)
    sets, unmapped = [], []
    for b in blocks:
        def field(cls: str) -> str:
            m = re.search(rf'<span class="{cls}">(.*?)</span>', b, re.S)
            return _text(m.group(1)) if m else ""
        name_ja = field("list_name")
        item_ja = field("list_item").lstrip("@").strip()
        nature_ja = field("list_nature").strip("()（） ")
        ability_ja = field("list_ability")
        ev_m = re.search(r'<li class="list_ev">(.*?)<div', b, re.S) or re.search(r'<li class="list_ev">(.*?)</li>', b, re.S)
        evs = {}
        for part in _text(ev_m.group(1)).split("/") if ev_m else []:
            if ":" in part:
                k, v = part.split(":", 1)
                if k.strip() in STATS_JA and v.strip().isdigit():
                    evs[STATS_JA[k.strip()]] = int(v.strip())
        move_m = re.search(r'<li class="list_move">(.*?)</li>', b, re.S)
        moves_ja = [_text(x) for x in re.findall(r"<a [^>]*>(.*?)</a>", move_m.group(1), re.S)] if move_m else []
        mon = {"name_ja": name_ja}
        try:
            mon["species"] = _species(name_ja, tables)
        except KeyError as exc:
            unmapped.append(str(exc))
        for key, value, table in (("item", item_ja, "items"), ("ability", ability_ja, "abilities")):
            if value:
                if _norm(value) in tables[table]:
                    mon[key] = tables[table][_norm(value)]
                else:
                    unmapped.append(f"{key} {value!r}")
        if nature_ja:
            if nature_ja in NATURES_JA:
                mon["nature"] = NATURES_JA[nature_ja]
            else:
                unmapped.append(f"nature {nature_ja!r}")
        # The board prints a Mega's own ability; the team sheet needs the base form's.
        base_abilities = (dex or {}).get(to_id(mon.get("species", "")), {}).get("abilities") or []
        if _norm(name_ja).startswith("メガ") and mon.get("ability") and base_abilities                 and to_id(mon["ability"]) not in base_abilities:
            mon["mega_ability_listed"] = mon["ability"]
            mon["ability"] = _ability_name(base_abilities[0], tables)
        mon["evs"] = evs
        mon["moves"] = []
        for mv in moves_ja:
            if _norm(mv) in tables["moves"]:
                mon["moves"].append(tables["moves"][_norm(mv)])
            else:
                unmapped.append(f"move {mv!r}")
        sets.append(mon)
    return {
        "title": _text(title_m.group(1)) if title_m else "",
        "date": f"{date_m.group(1)}-{int(date_m.group(2)):02d}-{int(date_m.group(3)):02d}" if date_m else "",
        "sets": sets,
        "unmapped": unmapped,
    }


def to_export(sets: list[dict]) -> str:
    out = []
    for m in sets:
        lines = [f"{m['species']}" + (f" @ {m['item']}" if m.get("item") else "")]
        if m.get("ability"):
            lines.append(f"Ability: {m['ability']}")
        lines.append("Level: 50")
        if m["evs"]:
            lines.append("EVs: " + " / ".join(f"{v} {k}" for k, v in m["evs"].items() if v > 0))
        if m.get("nature"):
            lines.append(f"{m['nature']} Nature")
        lines.extend(f"- {mv}" for mv in m["moves"])
        out.append("\n".join(lines))
    return "\n\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--season", type=int, default=9, help="yakkun season id (cup=); 9 = Season M-9 (Reg M-D)")
    ap.add_argument("--max-pages", type=int, default=5)
    ap.add_argument("--delay", type=float, default=1.5)
    ap.add_argument("--refresh", action="store_true", help="re-download pages instead of using the cache")
    ap.add_argument("--version", type=int, default=1, help="panel version (use 2 to keep frozen v1 untouched)")
    ap.add_argument("--out-panel", type=Path, default=None, help="override output panel JSON path")
    ap.add_argument("--out-teams", type=Path, default=None, help="override output teams directory")
    ap.add_argument(
        "--exclude-manifest",
        type=Path,
        default=None,
        help="split manifest whose train/dev families must be excluded (default: v2 if version>=2 else v1)",
    )
    args = ap.parse_args()

    out_panel = args.out_panel or (
        OUT_PANEL if args.version == 1
        else ROOT / f"config/selfplay/{REGULATION.compact}_singles_human_panel_v{args.version}.json"
    )
    out_teams = args.out_teams or (
        OUT_TEAMS if args.version == 1
        else ROOT / f"teams/{REGULATION.slug}_singles_human_v{args.version}"
    )
    if args.exclude_manifest is not None:
        split_manifest_path = args.exclude_manifest
    elif args.version >= 2 and (ROOT / f"data/{REGULATION.slug}/{REGULATION.compact}_singles_split_manifest_v2.json").is_file():
        split_manifest_path = ROOT / f"data/{REGULATION.slug}/{REGULATION.compact}_singles_split_manifest_v2.json"
    else:
        split_manifest_path = SPLIT_MANIFEST

    tables = _lookup_tables()
    dex = load_dex_lookup()
    post_ids: list[str] = []
    for page_no in range(1, args.max_pages + 1):
        url = f"{BASE}/bbs/party/list/?soft=4&rule=0&cup={args.season}" + (f"&page={page_no}" if page_no > 1 else "")
        # Listing pages change as new posts arrive; always refresh listing when building v2+ or --refresh
        listing = _get(url, f"list_s{args.season}_p{page_no}.html", args.delay, args.refresh or args.version >= 2)
        found = [p for p in re.findall(r'href="/bbs/party/(n\d+)"', listing) if p not in post_ids]
        if not found:
            break
        post_ids.extend(found)
    print(f"[yakkun] season {args.season}: {len(post_ids)} Singles posts", flush=True)

    posts, inputs = [], []
    for pid in post_ids:
        page = _get(f"{BASE}/bbs/party/{pid}", f"{pid}.html", args.delay, args.refresh)
        post = parse_post(page, tables, dex)
        post.update(post_id=pid, source_url=f"{BASE}/bbs/party/{pid}")
        posts.append(post)
        if len(post["sets"]) == 6 and not post["unmapped"]:
            inputs.append({"idx": len(posts) - 1, "export": to_export(post["sets"])})

    results = {r["idx"]: r for r in validate_batch_showdown(inputs, showdown_engine_root(), FORMAT_ID)} if inputs else {}
    pk = load_pikapro()
    split = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    known_families: set[str] = set()
    # Train and dev only: the sealed final panel stays unopened, and an overlap with it would not
    # leak training exposure into this evaluation-only panel.
    for name in ("train", "dev"):
        pool = json.loads((ROOT / split["splits"][name]["path"]).read_text(encoding="utf-8"))
        for t in pool.get("teams", []) if isinstance(pool.get("teams"), list) else []:
            if t.get("family_id"):
                known_families.add(t["family_id"])
        for packed in pool.get("packed_teams", []):
            sp = sorted(re.sub(r"[^a-z0-9]", "", (seg.split("|")[1] or seg.split("|")[0]).lower()) for seg in packed.split("]"))
            known_families.add(family_hash(sp))

    teams, rejected, seen = [], [], set()
    seen_fams: set[str] = set()
    out_teams.mkdir(parents=True, exist_ok=True)
    for stale in out_teams.glob("human_*.txt"):
        stale.unlink()
    for i, post in enumerate(posts):
        res = results.get(i)
        reason = None
        if len(post["sets"]) != 6:
            reason = [f"parsed {len(post['sets'])} sets"]
        elif post["unmapped"]:
            reason = [f"unmapped {u}" for u in post["unmapped"]]
        elif res is None or not res["ok"]:
            reason = res["problems"] if res else ["not validated"]
        else:
            pk_errs = pk.validate(res["packed_team"], FORMAT_ID)
            if pk_errs:
                reason = [f"pikapro: {e}" for e in pk_errs]
        if reason is None and res["packed_team"] in seen:
            reason = ["exact duplicate"]
        fam = family_hash(res["species_ids_sorted"]) if reason is None else None
        if reason is None and fam in known_families:
            reason = [f"species family already in {split_manifest_path.name} train/dev"]
        if reason is None and fam in seen_fams:
            reason = ["duplicate species family in panel"]
        if reason is not None:
            rejected.append({"post_id": post["post_id"], "source_url": post["source_url"], "problems": reason})
            continue
        seen.add(res["packed_team"])
        seen_fams.add(fam)
        team_id = f"human_{len(teams) + 1:03d}_yakkun_{post['post_id']}"
        export = next(x["export"] for x in inputs if x["idx"] == i)
        (out_teams / f"{team_id}.txt").write_text(export, encoding="utf-8", newline="\n")
        teams.append({
            "panel_index": len(teams),
            "team_id": team_id,
            "family_id": fam,
            "set_sha256": hashlib.sha256(res["packed_team"].encode("utf-8")).hexdigest(),
            "cohort": f"human_{REGULATION.compact}_season{args.season}",
            "source": "yakkun_party_board",
            "source_url": post["source_url"],
            "date": post["date"],
            "title": post["title"],
            "ev_source": "exact_post",
            "spread_provenance": "published_exact_6of6",
            "species": res["species"],
            "packed_team": res["packed_team"],
            "file": f"teams/{out_teams.name}/{team_id}.txt",
        })

    panel = {
        "schema": f"{REGULATION.compact}-singles-human-panel-v{args.version}",
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "regulation": REGULATION.code,
        "format_id": FORMAT_ID,
        "source": f"{BASE}/bbs/party/list/?soft=4&rule=0&cup={args.season}",
        "excluded_split_manifest": split_manifest_path.relative_to(ROOT).as_posix(),
        "usage_restriction": "evaluation_only: source robots.txt sets Content-Signal ai-train=no; never add to a training roster",
        "split": "prospective_eval",
        "team_count": len(teams),
        "unique_families": len({t["family_id"] for t in teams}),
        "posts_seen": len(posts),
        "rejected": rejected,
        "teams": teams,
    }
    out_panel.parent.mkdir(parents=True, exist_ok=True)
    out_panel.write_text(json.dumps(panel, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[yakkun] v{args.version}: {len(teams)} valid teams ({panel['unique_families']} families) -> {out_panel.relative_to(ROOT)}; {len(rejected)} rejected", flush=True)
    for r in rejected:
        print(f"  rejected {r['post_id']}: {r['problems'][:3]}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
