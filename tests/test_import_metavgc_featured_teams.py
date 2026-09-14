from scripts.import_metavgc_featured_teams import (
    assign_family_splits,
    enrich_pokepaste_export,
    source_normalizations,
)


RAW_TEAM = """Froslass @ Froslassite
Ability: Cursed Body
Tera Type: Ice
Timid Nature
- Blizzard
- Shadow Ball
- Aurora Veil
- Protect

Sneasler @ White Herb
Ability: Unburden
Tera Type: Fighting
Adamant Nature
- Close Combat
- Gunk Shot
- Fake Out
- Protect

Lycanroc-Dusk @ Focus Sash
Ability: Tough Claws
Tera Type: Rock
Adamant Nature
- Rock Slide
- Close Combat
- Accelerock
- Protect

Basculegion-M @ Life Orb
Ability: Adaptability
Tera Type: Ghost
Jolly Nature
- Wave Crash
- Last Respects
- Aqua Jet
- Protect

Kingambit @ Black Glasses
Ability: Defiant
Tera Type: Steel
Adamant Nature
- Kowtow Cleave
- Sucker Punch
- Swords Dance
- Protect

Scovillain @ Scovillainite
Ability: Moody
Tera Type: Grass
Bold Nature
- Overheat
- Giga Drain
- Rage Powder
- Protect
"""


def _meta_mon(item: str, *, hp: int = 2, atk: int = 0, spa: int = 32) -> dict:
    return {
        "name": item,
        "item": item,
        "evs": {"hp": hp, "atk": atk, "def": 0, "spa": spa, "spd": 0, "spe": 32},
    }


def test_enriches_exact_paste_with_level_and_champions_points() -> None:
    items = [
        "Froslassite",
        "White Herb",
        "Focus Sash",
        "Life Orb",
        "Black Glasses",
        "Scovillainite",
    ]
    team = {"id": "fixture", "pokemon": [_meta_mon(item) for item in items]}
    enriched = enrich_pokepaste_export(RAW_TEAM, team)
    assert enriched.count("Level: 50") == 6
    assert enriched.count("EVs:") == 6
    assert "Tera Type: Ice" in enriched
    assert enriched.count("- Protect") == 6


def test_repeated_families_stay_in_train_and_singletons_fill_all_splits() -> None:
    sizes = {"large": 6, "medium": 3, "small": 2}
    sizes.update({f"single_{index}": 1 for index in range(13)})
    assignments = assign_family_splits(sizes, total_teams=24)
    assert assignments["large"] == "train"
    assert assignments["medium"] == "train"
    assert assignments["small"] == "train"
    counts = {split: 0 for split in ("train", "validation", "holdout")}
    for family, split in assignments.items():
        counts[split] += sizes[family]
    assert counts == {"train": 16, "validation": 4, "holdout": 4}


def test_records_and_repairs_a_pokepaste_item_typo() -> None:
    typo = RAW_TEAM.replace("White Herb", "Sneaslerite")
    items = [
        "Froslassite",
        "White Herb",
        "Focus Sash",
        "Life Orb",
        "Black Glasses",
        "Scovillainite",
    ]
    team = {"id": "fixture", "pokemon": [_meta_mon(item) for item in items]}
    team["pokemon"][1]["name"] = "Sneasler"
    team["pokemon"][1]["original_base_id"] = "sneasler"
    corrections = source_normalizations(typo, team)
    enriched = enrich_pokepaste_export(typo, team)
    assert corrections[0]["pokepaste_value"] == "Sneaslerite"
    assert corrections[0]["metavgc_value"] == "White Herb"
    assert "Sneasler @ White Herb" in enriched


def test_uses_named_base_ability_from_structured_mega_record() -> None:
    raw = RAW_TEAM.replace("Ability: Cursed Body", "Ability: Snow Warning", 1)
    items = [
        "Froslassite",
        "White Herb",
        "Focus Sash",
        "Life Orb",
        "Black Glasses",
        "Scovillainite",
    ]
    team = {"id": "fixture", "pokemon": [_meta_mon(item) for item in items]}
    team["pokemon"][0]["baseAbility"] = {"name": "Cursed Body"}
    enriched = enrich_pokepaste_export(raw, team)
    assert "Froslass @ Froslassite\nAbility: Cursed Body" in enriched


def test_normalizes_metavgc_hisuian_form_header() -> None:
    raw = RAW_TEAM.replace(
        "Froslass @ Froslassite", "Zoroark [Hisuian Form] @ Froslassite", 1
    )
    items = [
        "Froslassite",
        "White Herb",
        "Focus Sash",
        "Life Orb",
        "Black Glasses",
        "Scovillainite",
    ]
    team = {"id": "fixture", "pokemon": [_meta_mon(item) for item in items]}
    enriched = enrich_pokepaste_export(raw, team)
    assert enriched.startswith("Zoroark-Hisui @ Froslassite")


def test_normalizes_windows_crcrlf_cache_artifact() -> None:
    items = [
        "Froslassite",
        "White Herb",
        "Focus Sash",
        "Life Orb",
        "Black Glasses",
        "Scovillainite",
    ]
    team = {"id": "fixture", "pokemon": [_meta_mon(item) for item in items]}
    enriched = enrich_pokepaste_export(RAW_TEAM.replace("\n", "\r\r\n"), team)
    assert len(enriched.split("\n\n")) == 6
