"""Contract tests for the bytes served to the Switch Play window."""
import json
import math
import statistics
import time
from pathlib import Path

import pytest

from src.battle_helper.dex import to_id
from src.battle_helper.providers.champions_battle_data import ChampionsBattleDataProvider
from src.battle_helper.providers.pikalytics import MetaProvider
from src.cv_bridge.switch_damage_bridge import SwitchDamageBridge
from src.switch_play import helper_view
from test_switch_state_machine import DEFAULT_TEAM_PATH, _obs, _opp, _own, _setup


TEAM = ["indeedee", "sneasler", "gholdengo", "gardevoir", "chandelure", "hydreigon"]


def _keys(names, **children):
    return dict(dict.fromkeys(names.split()), **children)


STATS = _keys("hp atk def spa spd spe")
SHARE = _keys("name pct")
FACT = _keys("name state pct source")
HIT = _keys("attacker attacker_key target target_key move move_type min_pct max_pct ko_text is_spread source "
           "hp_low hp_high hp_max")
REFERENCE = _keys("ability_name ability_effect possible_abilities assumed_mega_label effective_speed_text "
                  "effective_speed_modifiers", base_stats=STATS, assumed_mega_stats=STATS)
BATTLER = _keys("key side slot_index entity_id species form_label icon icon_missing types status boosts "
                "survival_text fixed", hp=_keys("pct text"), item=FACT, ability=FACT, moves=[_keys("name pct seen")],
                speed=_keys("low high exact text modifiers"), speed_vs=[_keys("key species verdict")],
                best_hit=HIT, biggest_threat=HIT, reference=REFERENCE)
SCOUT = _keys("species icon icon_missing types spread_text matched_team_count revealed fainted",
              base_stats=STATS, speed_range=_keys("low high"), items=[SHARE], abilities=[SHARE], moves=[SHARE])
CELL = _keys("target_key target min_pct max_pct env_min_pct env_max_pct ko_text immune status_move text")
THREAT = _keys("attacker_key attacker move damage_text max_pct source_label hp_low hp_high hp_max")
MARK = _keys("key side species form_label icon frac frac_low frac_high lane exact interval unknown "
             "assumed value_text modifiers")
SETS = _keys("mode mode_label mode_blurb source_attribution",
             hypotheses=[_keys("roster_name match_category match_reasons contradictions members_summary")],
             bundles=[_keys("label selected weight_text coverage_note source_name source_url",
                            members=[_keys("species slot_key spread_text item ability missing")])])
VIEW = _keys("schema fingerprint mode battle_index turn available error engine_version dex_version",
             usage_source=_keys("kind label date"), battlers=dict.fromkeys(("opp_a", "opp_b", "own_a", "own_b"), BATTLER),
             scouting=[SCOUT], sets=SETS,
             damage=[_keys("attacker_key attacker", rows=[_keys("move move_type is_spread spread_label", cells=[CELL])])],
             threats=[_keys("defender_key defender survival_text", revealed=[THREAT], possible=[THREAT])],
             speed_line=_keys("trick_room caption", domain=_keys("low high"), ticks=[_keys("value frac")], marks=[MARK]))


def _check_shape(obj, schema, path="view"):
    if obj is None or schema is None:
        return
    if isinstance(schema, list):
        assert isinstance(obj, list), path
        for entry in obj:
            _check_shape(entry, schema[0], path)
        return
    assert obj.keys() == schema.keys(), (path, obj.keys() ^ schema.keys())
    for field, nested in schema.items():
        value = obj[field]
        if value is not None and (field == "pct" or field.endswith("_pct")):
            assert 0 <= value <= 100 and value == round(value, 1), (path, field, value)
        _check_shape(value, nested, f"{path}.{field}")


def _read(builder):
    fingerprint, body = builder.snapshot()
    view = json.loads(body.decode("utf-8"))
    _check_shape(view, VIEW)
    assert view["schema"] == "switch-play-helper-v1"
    assert view["fingerprint"] == fingerprint == builder.fingerprint
    assert view["error"] is None, view["error"]
    return view


@pytest.fixture(scope="module")
def bridge():
    specs, *_ = _setup()
    bridge = SwitchDamageBridge(DEFAULT_TEAM_PATH, specs)
    try:
        assert bridge.available
        yield bridge
    finally:
        bridge.close()


@pytest.fixture
def board(bridge):
    bridge.clear_cache()
    _, _, _, mem, _ = _setup()
    mem.update_teampreview(1.0, TEAM.copy())
    return mem, helper_view.HelperViewBuilder(bridge)


def _warm(mem, bridge):
    mem.update_teampreview_own_selections(2.0, ["froslass", "regice", "ninetalesalola", "heatran"])
    mem.own_mega_used = True
    mem.own_mega_species = "froslassmega"
    mem.weather = "Snow"
    mem.ingest(_obs(10.0, "TURN_DECISION", own_a=_own(0, "regice", 187, 187),
                    own_b=_own(1, "froslass", 145, 145), opp_a=_opp(0, "indeedeef", 100.0),
                    opp_b=_opp(1, "sneasler", 68.0), field_banner={"kind": "terrain", "name": "Psychic Terrain"}))
    assert bridge.compute(mem)["ready"]


def _forbid_engine(*args, **kwargs):
    pytest.fail("view construction called analyze")


def test_empty_and_preview(board, bridge, monkeypatch):
    mem, builder = board
    monkeypatch.setattr(bridge.service, "analyze", _forbid_engine)
    assert builder.snapshot()[0] == "empty"
    assert _read(builder)["mode"] == "none"
    assert builder.update(mem, physical_screen="TEAM_PREVIEW")
    view = _read(builder)
    assert view["mode"] == "preview" and view["available"]
    scouts = view["scouting"]
    assert [to_id(s["species"]) for s in scouts] == TEAM
    assert all(not s["revealed"] and not s["fainted"] for s in scouts)
    assert all(len(s["moves"]) <= 6 and len(s["items"]) <= 3 and len(s["abilities"]) <= 2 for s in scouts)
    assert all(s["speed_range"]["low"] < s["speed_range"]["high"] for s in scouts)
    assert not any(view["battlers"].values())
    assert view["damage"] == view["threats"] == [] and view["speed_line"] is None
    assert view["sets"]["hypotheses"] and view["sets"]["bundles"]
    assert not builder.update(mem, physical_screen="ANIMATION")
    mem.opp_fainted.add("sneasler")
    assert builder.update(mem, physical_screen="TEAM_PREVIEW")
    assert _read(builder)["scouting"][1]["fainted"]
    mem.enemy_team[1] = "unknown"
    assert builder.update(mem, physical_screen="TEAM_PREVIEW")
    unknown = _read(builder)["scouting"][1]
    assert unknown["species"] == "unknown" and unknown["speed_range"] is None


def test_battle_view_and_timing(board, bridge, monkeypatch):
    mem, builder = board
    _warm(mem, bridge)
    monkeypatch.setattr(bridge.service, "analyze", _forbid_engine)
    samples = []
    for _ in range(20):
        mem.turn += 1
        start = time.perf_counter()
        changed = builder.update(mem, physical_screen="TURN_DECISION")
        samples.append((time.perf_counter() - start) * 1000)
        assert changed
    p95 = sorted(samples)[math.ceil(.95 * len(samples)) - 1]
    print(f"20 warm builds: p50={statistics.median(samples):.2f} ms, p95={p95:.2f} ms, max={max(samples):.2f} ms")
    assert max(samples) < 150
    view = _read(builder)
    assert view["mode"] == "battle" and view["available"]
    assert view["engine_version"] and view["dex_version"]
    battlers = view["battlers"]
    for key, side, index, eid in (
        ("opp_a", "them", 0, "them:indeedeef"), ("opp_b", "them", 1, "them:sneasler"),
        ("own_a", "us", 0, "us:regice"), ("own_b", "us", 1, "us:froslass"),
    ):
        mon = battlers[key]
        assert (mon["key"], mon["side"], mon["slot_index"], mon["entity_id"]) == (key, side, index, eid)
        assert len(mon["speed_vs"]) == 2
        if side == "them":
            assert mon["best_hit"]["target_key"] == key and mon["biggest_threat"] is None
            assert len(mon["moves"]) <= 4
        else:
            assert mon["biggest_threat"]["target_key"] == key and mon["survival_text"]
            assert mon["best_hit"] is None and mon["item"]["state"] == "team"
    assert battlers["opp_b"]["hp"]["text"] == "68%" and battlers["own_a"]["hp"]["text"] == "187/187"
    assert [g["attacker_key"] for g in view["damage"]] == ["own_a", "own_b"]
    assert [g["defender_key"] for g in view["threats"]] == ["own_a", "own_b"]
    marks = view["speed_line"]["marks"]
    assert len(marks) == 4 and {m["key"] for m in marks} == set(battlers)
    assert all(0 <= m["frac"] <= 1 for m in marks)
    assert all(s["revealed"] for s in view["scouting"][:2])


def test_failed_recompute_clears_published_battle(board, bridge, monkeypatch):
    mem, builder = board
    _warm(mem, bridge)
    assert builder.update(mem, physical_screen="TURN_DECISION")
    assert _read(builder)["mode"] == "battle"

    def fail_analysis(*args, **kwargs):
        raise RuntimeError("analysis failed")

    monkeypatch.setattr(bridge.service, "analyze", fail_analysis)
    original_weather = mem.weather
    mem.weather = ""
    payload = bridge.compute(mem)
    assert payload["available"] is False and payload["error"] == "RuntimeError: analysis failed"
    assert bridge.last_analysis is None
    assert builder.update(mem, physical_screen="TURN_DECISION")
    assert _read(builder)["mode"] in ("preview", "none")

    # Back on the cached board: the payload comes from the cache and the helper snapshot with it.
    mem.weather = original_weather
    assert bridge.compute(mem)["available"] is True
    assert bridge.last_analysis is not None
    assert builder.update(mem, physical_screen="TURN_DECISION")
    assert _read(builder)["mode"] == "battle"


def test_override_cache_and_results(board, bridge):
    mem, builder = board
    _warm(mem, bridge)
    payload = bridge.last_payload
    analysis = bridge.last_analysis
    assert builder.update(mem, physical_screen="TURN_DECISION")
    old = builder.snapshot()
    assert bridge.compute(mem) is payload and bridge.last_analysis is analysis
    assert not builder.update(mem, physical_screen="ANIMATION")
    assert builder.snapshot() is old
    mem.apply_manual_override(dict(action="set_opp_boost", species_id="sneasler", stat="spd", value=1), t_s=11)
    assert bridge.compute(mem)["ready"] and bridge.last_analysis is not analysis
    assert builder.update(mem, physical_screen="TURN_DECISION") and builder.fingerprint != old[0]
    foe = _read(builder)["battlers"]["opp_b"]
    assert "boosts" in foe["fixed"] and foe["boosts"]["spd"] == 1
    mem.apply_manual_override(dict(action="set_opp_meta", species_id="sneasler", item="Psychic Seed",
                                   ability="Unburden"), t_s=12)
    mem.opp_revealed_moves["sneasler"] = ["Protect", "Close Combat"]
    bridge.compute(mem)
    assert builder.update(mem, physical_screen="TURN_DECISION")
    foe = _read(builder)["battlers"]["opp_b"]
    assert set(foe["fixed"]) == {"boosts", "item", "ability"}
    assert foe["item"]["state"] == foe["ability"]["state"] == "seen"
    assert [m["name"] for m in foe["moves"] if m["seen"]] == ["Protect", "Close Combat"]
    assert all(m["seen"] for m in foe["moves"][:2])
    assert len({m["name"] for m in foe["moves"]}) == len(foe["moves"]) <= 4
    bridge.clear_cache()
    assert bridge.last_analysis is bridge.last_snapshot is bridge.last_battle_index is None
    assert bridge.last_own_slot_by_eid == bridge.last_opp_slot_by_eid == {}
    assert builder.update(mem, physical_screen="RESULTS")
    assert _read(builder)["mode"] == "none"
    assert bridge.compute(mem)["ready"]
    bridge.set_own_team(DEFAULT_TEAM_PATH, mem.own_specs)
    assert bridge.last_analysis is bridge.last_snapshot is bridge.last_battle_index is None
    assert bridge.last_own_slot_by_eid == bridge.last_opp_slot_by_eid == {}


def test_preview_usage_falls_back_per_species(board, bridge, monkeypatch):
    mem, builder = board
    game = ChampionsBattleDataProvider({
        "provenance": {"generated_at": "2026-12-01"},
        "species": {"sneasler": {"name": "Sneasler", "items": [{"name": "Psychic Seed", "percent": 81.23}]}},
    })
    meta = MetaProvider({
        "format": {"data_date": "2026-11-30"},
        "pokemon": {sp: {"items": [{"name": "Focus Sash", "usage_pct": 65.43}]} for sp in ("sneasler", "gholdengo")},
    })
    monkeypatch.setattr(bridge.service, "battle_data", game)
    monkeypatch.setattr(bridge.service, "meta", meta)
    monkeypatch.setattr(bridge.service, "analyze", _forbid_engine)
    assert builder.update(mem, physical_screen="TEAM_PREVIEW")
    view = _read(builder)
    assert view["usage_source"] == dict(kind="in_game", label="In-game ranked usage", date="2026-12-01")
    scouts = {to_id(s["species"]): s for s in view["scouting"]}
    assert scouts["sneasler"]["items"] == [dict(name="Psychic Seed", pct=81.2)]
    assert scouts["gholdengo"]["items"] == [dict(name="Focus Sash", pct=65.4)]
    assert scouts["hydreigon"]["items"] == []
    monkeypatch.setattr(bridge.service, "battle_data", None)
    assert builder.update(mem, physical_screen="TEAM_PREVIEW")
    assert _read(builder)["usage_source"] == dict(kind="pikalytics", label="Pikalytics", date="2026-11-30")


def test_error_publication(board, monkeypatch):
    mem, builder = board
    def broken(**kwargs):
        raise ValueError("scouting unavailable")
    monkeypatch.setattr(helper_view, "build_helper_view", broken)
    assert builder.update(mem, physical_screen="TEAM_PREVIEW")
    fingerprint, body = builder.snapshot()
    view = json.loads(body)
    _check_shape(view, VIEW)
    assert view["error"] == "ValueError: scouting unavailable" and view["mode"] == "preview"
    assert fingerprint == view["fingerprint"] and not view["available"]


def test_no_hardcoded_regulation():
    for path in Path(helper_view.__file__).parent.glob("*.py"):
        source = path.read_text(encoding="utf-8")
        for literal in ("reg_md", "gen9champions", '"MD"', '"MC"'):
            assert literal not in source, (path, literal)
