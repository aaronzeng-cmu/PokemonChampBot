"""Public-team matching and metagame fallback.

The behaviour under test is what the matcher is allowed to conclude: a roster
overlap ranks a team, a revealed move that a published set cannot contain
eliminates it, an item mismatch does not, and the unlisted-team alternative is
never dropped.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.battle_helper.contracts import Provenance
from src.battle_helper.dex import DexUnavailable, get_dex
from src.battle_helper.providers.pikalytics import MetaProvider, load_pikalytics
from src.battle_helper.providers.vgcpastes import (
    LocalCorpus,
    base_species_id,
    load_local_public_teams,
    record_from_paste,
    rosters_from_species_lists,
)
from src.battle_helper.contracts import CandidateSource
from src.battle_helper.spec import snapshot_from_spec
from src.battle_helper.stats import StatSystem
from src.battle_helper.team_index import (
    RevealedConstraints,
    build_team_index,
    bundles_from_hypotheses,
    constraints_from_snapshot,
    match_teams,
    meta_bundles,
)

FIXTURES = Path(__file__).parent / "fixtures" / "battle_helper"

TEAM_A = """Rillaboom @ Life Orb
Ability: Grassy Surge
Level: 50
EVs: 16 HP / 32 Atk / 8 SpD / 10 Spe
Adamant Nature
- Grassy Glide
- Wood Hammer
- U-turn
- Fake Out

Sneasler @ Focus Sash
Ability: Poison Touch
Level: 50
EVs: 8 HP / 32 Atk / 26 Spe
Jolly Nature
- Close Combat
- Dire Claw
- Fake Out
- Protect

Incineroar @ Sitrus Berry
Ability: Intimidate
Level: 50
EVs: 24 HP / 26 Atk / 6 Def / 10 SpD
Adamant Nature
- Flare Blitz
- Knock Off
- Fake Out
- Parting Shot

Salamence @ Salamencite
Ability: Intimidate
Level: 50
EVs: 8 HP / 30 Atk / 28 Spe
Jolly Nature
- Dragon Claw
- Earthquake
- Rock Slide
- Protect

Kingambit @ Chople Berry
Ability: Defiant
Level: 50
EVs: 32 HP / 32 Atk / 1 SpD
Adamant Nature
- Kowtow Cleave
- Low Kick
- Sucker Punch
- Protect

Gholdengo @ Choice Specs
Ability: Good as Gold
Level: 50
EVs: 16 HP / 4 Def / 32 SpA / 4 SpD / 10 Spe
Modest Nature
- Make It Rain
- Shadow Ball
- Thunderbolt
- Protect
"""

# Same roster, different spreads and items: must stay a separate candidate.
TEAM_B = TEAM_A.replace("Life Orb", "Grassy Seed").replace("16 HP / 32 Atk / 8 SpD / 10 Spe", "32 HP / 24 Atk / 10 Def")

# One species swapped out, and Rillaboom without U-turn.
TEAM_C = TEAM_A.replace("Gholdengo", "Pelipper").replace("- U-turn", "- High Horsepower")


@pytest.fixture(scope="module")
def dex():
    try:
        return get_dex()
    except DexUnavailable as exc:
        pytest.skip(str(exc))


def source(name: str) -> CandidateSource:
    return CandidateSource(kind="published_team", name=name, url=f"https://example.invalid/{name}")


@pytest.fixture(scope="module")
def corpus(dex) -> LocalCorpus:
    records = tuple(
        record_from_paste(text, dex=dex, team_id=team_id, source=source(team_id))
        for team_id, text in (("team_a", TEAM_A), ("team_b", TEAM_B), ("team_c", TEAM_C))
    )
    return LocalCorpus(records=records, source_paths=("in_memory",))


@pytest.fixture(scope="module")
def index(dex, corpus):
    return build_team_index(dex, corpus=corpus, meta=None, include_meta_rosters=False)


def test_paste_records_keep_spreads_and_source(dex, corpus):
    record = corpus.records[0]
    assert len(record.members) == 6
    assert record.has_spreads
    assert record.source.url.endswith("team_a")
    rillaboom = record.member_for("Rillaboom")
    assert rillaboom is not None
    assert rillaboom.spread is not None
    assert rillaboom.spread.system is StatSystem.CHAMPIONS_POINTS
    assert rillaboom.item == "Life Orb"
    assert record.missing_fields == ()


def test_mega_stone_folds_into_the_base_species_for_roster_matching(dex, corpus):
    record = corpus.records[0]
    assert "salamence" in record.roster
    assert "salamencemega" not in record.roster
    salamence = record.member_for("Salamence")
    assert salamence is not None and salamence.mega_species == "Salamence-Mega"
    assert base_species_id(dex, "Salamence-Mega") == "salamence"


def test_incomplete_public_team_is_retained_with_named_gaps(dex):
    paste = (
        "Rillaboom @ Life Orb\nAbility: Grassy Surge\nLevel: 50\n- Grassy Glide\n- Fake Out\n\n"
        "Sneasler\nAbility: Poison Touch\nLevel: 50\n- Close Combat\n"
    )
    record = record_from_paste(paste, dex=dex, team_id="open_sheet", source=source("sheet"))
    assert not record.has_spreads
    assert any(gap.endswith(":spread") for gap in record.missing_fields)
    assert any(gap.endswith(":moves") for gap in record.missing_fields)
    assert record.completeness < 1.0


def test_index_deduplicates_identical_builds_but_keeps_both_links(dex, corpus):
    duplicated = LocalCorpus(
        records=corpus.records + (record_from_paste(TEAM_A, dex=dex, team_id="team_a_copy", source=source("mirror")),)
    )
    index = build_team_index(dex, corpus=duplicated, meta=None, include_meta_rosters=False)
    assert index.size == 3
    merged = next(record for record in index.records if record.team_id == "team_a")
    assert any(note.startswith("also_listed_as:") for note in merged.notes)


def test_same_roster_different_spreads_stay_separate(dex, index):
    a = next(record for record in index.records if record.team_id == "team_a")
    b = next(record for record in index.records if record.team_id == "team_b")
    assert a.roster == b.roster
    assert a.content_hash != b.content_hash


def test_full_preview_ranks_the_matching_rosters_first(dex, index):
    preview = ["Rillaboom", "Sneasler", "Incineroar", "Salamence", "Kingambit", "Gholdengo"]
    hypotheses = match_teams(index, preview, {}, dex=dex)
    listed = [item for item in hypotheses if not item.is_unknown_alternative]
    assert [item.hypothesis_id for item in listed[:2]] == ["team:team_a", "team:team_b"]
    assert all(item.match_category == "exact_roster" for item in listed[:2])
    assert hypotheses[-1].is_unknown_alternative


def test_revealed_move_absent_from_a_complete_set_eliminates_that_team(dex, index):
    preview = ["Rillaboom", "Sneasler", "Incineroar", "Salamence", "Kingambit", "Pelipper"]
    constraints = {
        "them:0": RevealedConstraints(species="Rillaboom", moves=frozenset({"uturn"}))
    }
    hypotheses = match_teams(index, preview, constraints, dex=dex)
    ids = {item.hypothesis_id for item in hypotheses}
    # team_c swapped U-turn for High Horsepower, so a revealed U-turn rules it out.
    assert "team:team_c" not in ids
    assert "team:team_a" in ids


def test_item_mismatch_softens_a_match_without_eliminating_it(dex, index):
    preview = ["Rillaboom", "Sneasler", "Incineroar", "Salamence", "Kingambit", "Gholdengo"]
    constraints = {
        "them:0": RevealedConstraints(species="Rillaboom", item="Assault Vest", moves=frozenset({"grassyglide"}))
    }
    hypotheses = match_teams(index, preview, constraints, dex=dex)
    team_a = next(item for item in hypotheses if item.hypothesis_id == "team:team_a")
    assert any("item" in conflict for conflict in team_a.contradictions)
    assert any("revealed move" in reason for reason in team_a.match_reasons)


def test_weak_species_overlap_is_not_reported_as_a_candidate(dex, index):
    hypotheses = match_teams(index, ["Rillaboom", "Farigiraf", "Milotic", "Torkoal", "Raichu", "Absol"], {}, dex=dex)
    listed = [item for item in hypotheses if not item.is_unknown_alternative]
    assert listed == []
    assert hypotheses[-1].is_unknown_alternative


def test_partial_preview_still_matches(dex, index):
    hypotheses = match_teams(index, ["Rillaboom", "Sneasler", "Kingambit"], {}, dex=dex)
    listed = [item for item in hypotheses if not item.is_unknown_alternative]
    assert listed
    assert all(item.match_category == "partial_roster" for item in listed)


def test_bundles_assign_whole_sides_together(dex, index):
    spec = json.loads((FIXTURES / "board_reg_mc_turn4.json").read_text(encoding="utf-8"))
    built = snapshot_from_spec(spec, dex)
    constraints = constraints_from_snapshot(built.snapshot, dex)
    assert set(constraints) == {"them:0", "them:1"}
    hypotheses = match_teams(index, spec["them_preview"], constraints, dex=dex)
    bundles = bundles_from_hypotheses(hypotheses, built.snapshot, dex=dex)
    assert bundles
    first = bundles[0]
    assert first.provenance is Provenance.PUBLISHED_CANDIDATE
    # Both opposing actives are assigned in one bundle, preserving correlations.
    assert set(first.assignment) == {"them:0", "them:1"}
    assert first.weight is None and not first.has_defensible_weight


def test_constraints_only_carry_what_was_revealed(dex):
    spec = json.loads((FIXTURES / "board_reg_mc_turn4.json").read_text(encoding="utf-8"))
    built = snapshot_from_spec(spec, dex)
    constraints = constraints_from_snapshot(built.snapshot, dex)
    rillaboom = constraints["them:0"]
    assert rillaboom.moves == frozenset({"grassyglide", "fakeout"})
    assert rillaboom.ability == "Grassy Surge"
    assert rillaboom.item is None, "no item was revealed, so none may be asserted"


def test_roster_only_records_have_no_stats(dex):
    records = rosters_from_species_lists(
        [["Rillaboom", "Sneasler", "Incineroar", "Salamence", "Kingambit", "Gholdengo"]],
        dex=dex,
        source=source("tournament"),
        id_prefix="meta_roster",
    )
    assert len(records) == 1
    record = records[0]
    assert not record.has_spreads
    assert all(not member.has_spread for member in record.members)
    assert all("roster_only_record" in member.notes for member in record.members)


# --- metagame fallback ------------------------------------------------------


def test_local_meta_cache_loads_or_skips(dex):
    meta = load_pikalytics()
    if meta is None:
        pytest.skip("no local Pikalytics cache")
    assert meta.species_count > 0
    top = meta.usage_ranked()[0]
    assert top.usage_pct > 0
    assert top.moves and top.items and top.abilities


def test_marginal_candidate_is_labelled_as_a_composition(dex):
    payload = {
        "format": {"format_code": dex.format_id, "data_date": "2026-05"},
        "fetched_at": "2026-05-01T00:00:00Z",
        "pokemon": {
            "Rillaboom": {
                "species": "Rillaboom",
                "usage_pct": 37.6,
                "moves": [{"name": "Fake Out", "usage_pct": 56.3}, {"name": "Grassy Glide", "usage_pct": 38.0},
                          {"name": "Wood Hammer", "usage_pct": 30.5}, {"name": "U-turn", "usage_pct": 23.4}],
                "items": [{"name": "Life Orb", "usage_pct": 29.2}, {"name": "Sitrus Berry", "usage_pct": 17.7}],
                "abilities": [{"name": "Grassy Surge", "usage_pct": 99.0}],
                "top_evs": "16 HP / 32 Atk / 8 SpD / 10 Spe",
                "top_nature": "Adamant",
                "top_spread_pct": 12.5,
                "featured_sets": [
                    {
                        "author": "someone", "record": "8-0", "event": "limitless-1",
                        "team_pokemon": ["Rillaboom", "Sneasler", "Incineroar", "Salamence", "Kingambit", "Gholdengo"],
                        "ability": "Grassy Surge", "item": "Miracle Seed",
                        "moves": ["Wood Hammer", "Grassy Glide", "High Horsepower", "Fake Out"],
                    }
                ],
            }
        },
    }
    meta = MetaProvider(payload)
    candidate = meta.marginal_candidate("Rillaboom", dex=dex)
    assert candidate is not None
    assert candidate.spread is not None and candidate.spread.values["atk"] == 32
    assert candidate.item == "Life Orb"
    assert candidate.moves == ("Fake Out", "Grassy Glide", "Wood Hammer", "U-turn")
    assert "composed_from_independent_marginals" in candidate.notes
    # Marginals must never masquerade as a frequency-weighted published build.
    assert candidate.weight is None and candidate.weight_basis == "none"
    assert candidate.source.kind == "meta_marginal"

    featured = meta.featured_candidates("Rillaboom", dex=dex)
    assert len(featured) == 1
    assert featured[0].item == "Miracle Seed"
    assert "spread_borrowed_from_top_marginal_not_this_player" in featured[0].notes
    assert meta.featured_rosters()


def test_meta_bundles_cover_both_opposing_actives(dex):
    if load_pikalytics() is None:
        pytest.skip("no local Pikalytics cache")
    spec = json.loads((FIXTURES / "board_reg_mc_turn4.json").read_text(encoding="utf-8"))
    built = snapshot_from_spec(spec, dex)
    bundles = meta_bundles(built.snapshot, load_pikalytics(), dex=dex)
    assert bundles
    marginal = bundles[0]
    assert marginal.provenance is Provenance.META_ASSUMPTION
    assert set(marginal.assignment) == {"them:0", "them:1"}
    assert not marginal.has_defensible_weight


def test_local_corpus_loader_reports_problems_instead_of_raising(dex, tmp_path):
    empty = load_local_public_teams(dex, pool_dir=tmp_path / "missing", csv_cache=tmp_path / "nope.csv")
    assert empty.records == ()
    assert any("public_team_dir_missing" in problem for problem in empty.problems)
