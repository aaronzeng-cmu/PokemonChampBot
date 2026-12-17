"""Persistent direct metadata records survive refresh failures and restarts."""

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from config.regulation import REGULATION
from src.battle_helper.meta_cache import MetaCache, provider_payload
from src.battle_helper.providers.champions_battle_data import ChampionsBattleDataProvider


class Clock:
    value = 1_800_000_000.0
    def __call__(self): return self.value


def index_entry(species="pikachu", fmt="Singles"):
    return {"name": species.title(), "showdownId": species,
            "battleDataCsvs": [{"season": "Current", "format": fmt}],
            "summary": {"primary": {"hp": 110, "attack": 75}}}


def battle(species="pikachu", fmt="Singles", percent=15.0):
    return {"pokemon": species.title(), "showdownId": species, "format": fmt,
            "season": "Current", "source": f"battle_data/{fmt}/{species}.csv",
            "rows": [{"category": "move", "name": "Thunderbolt", "percentage_value": 90.0, "rank": 1},
                     {"category": "stat_points", "percentage_value": percent, "rank": 1,
                      "hp_points": 2, "attack_points": 0, "defense_points": 0,
                      "sp_atk_points": 32, "sp_def_points": 0, "speed_points": 32}]}


def test_cold_warm_stale_retention_and_restart(tmp_path):
    clock = Clock()
    cache = MetaCache(home=tmp_path, now=clock)
    assert cache.get("Singles", "pikachu").status == "missing"
    cache.put("Singles", "pikachu", battle(), index_entry(), source_timestamp="2026-09-26T00:00:00Z")
    reopened = MetaCache(home=tmp_path, now=clock)
    assert reopened.get("Singles", "pikachu").status == "fresh"
    assert reopened.get("Doubles", "pikachu").status == "missing"
    clock.value += 25 * 3600
    result = reopened.get("Singles", "pikachu")
    assert result.status == "stale" and result.source_timestamp == "2026-09-26T00:00:00Z"
    original_age = result.retrieved_at
    with pytest.raises(ValueError):
        reopened.put("Singles", "pikachu", battle(species="raichu"), index_entry())
    assert reopened.get("Singles", "pikachu").retrieved_at == original_age
    clock.value += 15 * 24 * 3600
    assert reopened.get("Singles", "pikachu").status == "missing"


def test_formats_and_provider_payload_stay_separate(tmp_path):
    cache = MetaCache(home=tmp_path)
    for fmt in ("Singles", "Doubles"):
        cache.put(fmt, "pikachu", battle(fmt=fmt), index_entry(fmt=fmt))
    for fmt in ("Singles", "Doubles"):
        provider = ChampionsBattleDataProvider(provider_payload(cache, fmt, ["pikachu"]))
        assert provider.format == fmt and provider.species_count == 1
        assert provider.get("pikachu").has_spreads
    assert cache._path("Singles", "pikachu") != cache._path("Doubles", "pikachu")
    assert REGULATION.slug in str(cache.root)


@pytest.mark.parametrize("change", [
    lambda p: p.update(showdownId="raichu"),
    lambda p: p.update(format="Doubles"),
    lambda p: p["rows"][1].update(sp_atk_points=33),
    lambda p: p["rows"][1].update(percentage_value=float("nan")),
])
def test_invalid_refresh_cannot_replace_existing(tmp_path, change):
    cache = MetaCache(home=tmp_path)
    cache.put("Singles", "pikachu", battle(), index_entry())
    path = cache._path("Singles", "pikachu")
    original = path.read_bytes()
    payload = battle()
    change(payload)
    with pytest.raises(ValueError):
        cache.put("Singles", "pikachu", payload, index_entry())
    assert path.read_bytes() == original


def test_corrupt_cache_is_missing_and_can_be_replaced(tmp_path):
    cache = MetaCache(home=tmp_path)
    cache.put("Singles", "pikachu", battle(), index_entry())
    path = cache._path("Singles", "pikachu")
    path.write_text('{"entry": NaN}', encoding="utf-8")
    assert cache.get("Singles", "pikachu").status == "missing"
    cache.put("Singles", "pikachu", battle(), index_entry())
    assert cache.get("Singles", "pikachu").status == "fresh"
    value = json.loads(path.read_text(encoding="utf-8"))
    value["entry"]["spreads"][0]["points"]["spe"] = 100
    path.write_text(json.dumps(value), encoding="utf-8")
    assert cache.get("Singles", "pikachu").status == "missing"


def test_negative_cooldown_claim_and_relevance_persist(tmp_path):
    clock = Clock()
    first = MetaCache(home=tmp_path, now=clock)
    first.put_negative("Singles", "missingno", "not_in_index")
    assert first.get("Singles", "missingno").status == "negative"
    first.set_cooldown("Singles", "pikachu", clock.value + 300)
    assert not first.claim("Singles", "pikachu")
    first.remember("Singles", "pikachu")
    second = MetaCache(home=tmp_path, now=clock)
    assert second.cooldown_until("Singles", "pikachu") == clock.value + 300
    assert second.relevant("Singles") == ["pikachu"]
    assert second.relevant("Doubles") == []
    clock.value += 301
    assert second.claim("Singles", "pikachu")
    assert not first.claim("Singles", "pikachu")
    second.release("Singles", "pikachu")
    assert first.claim("Singles", "pikachu")
    clock.value += 6 * 3600 + 1
    assert second.get("Singles", "missingno").status == "missing"


def test_negative_never_overwrites_valid_entry(tmp_path):
    cache = MetaCache(home=tmp_path)
    cache.put("Singles", "pikachu", battle(), index_entry())
    cache.put_negative("Singles", "pikachu", "HTTP 404")
    assert cache.get("Singles", "pikachu").entry is not None


def test_index_validated_on_load_and_invalid_write_preserves_old(tmp_path):
    cache = MetaCache(home=tmp_path)
    payload = {"pokemon": [index_entry()]}
    cache.put_index(payload)
    assert cache.get_index()[0] == "fresh"
    with pytest.raises(ValueError):
        cache.put_index({"pokemon": [None]})
    assert cache.get_index()[1] == payload
    cache.index_path.write_text("broken", encoding="utf-8")
    assert cache.get_index() == ("missing", None)


def test_eviction_keeps_active_provider_snapshot(tmp_path):
    cache = MetaCache(home=tmp_path, max_bytes=65536)
    cache.put("Singles", "pikachu", battle(), index_entry())
    provider = ChampionsBattleDataProvider(provider_payload(cache, "Singles", ["pikachu"]))
    cache._path("Singles", "pikachu").unlink()
    cache.prune()
    assert provider.get("pikachu").has_spreads
    assert cache.get("Singles", "pikachu").status == "missing"


def test_concurrent_instances_atomic_write_and_single_claim(tmp_path):
    a, b = MetaCache(home=tmp_path), MetaCache(home=tmp_path)
    with ThreadPoolExecutor(max_workers=2) as pool:
        claims = list(pool.map(lambda cache: cache.claim("Doubles", "pikachu"), (a, b)))
    assert sorted(claims) == [False, True]
    a.release("Doubles", "pikachu")
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda cache: cache.put("Doubles", "pikachu", battle(fmt="Doubles"), index_entry(fmt="Doubles")), (a, b)))
    assert a.get("Doubles", "pikachu").status == "fresh"
    assert not list(cache_file for cache_file in a.root.rglob(".pending-*.json"))


def test_byte_cap_evicts_oldest_and_cleans_obsolete_schema(tmp_path):
    clock = Clock()
    cache = MetaCache(home=tmp_path, now=clock, max_bytes=65536)
    obsolete = cache.root.parent.parent / "schema-0" / REGULATION.slug / "Singles"
    obsolete.mkdir(parents=True)
    (obsolete / "old.json").write_text("{}", encoding="utf-8")
    for n in range(12):
        species = f"species{n}"
        payload = battle(species)
        payload["rows"].extend({"category": "move", "name": f"Long move name {i} for species {n}",
                                "percentage_value": 1.0, "rank": i + 2} for i in range(120))
        cache.put("Singles", species, payload, index_entry(species))
        clock.value += 1
    assert cache.get("Singles", "species0").status == "missing"
    assert cache.get("Singles", "species11").status == "fresh"
    assert not obsolete.exists()
    assert sum(path.stat().st_size for path in cache.root.rglob("*.json")) <= cache.max_bytes


def test_interrupted_atomic_replace_keeps_old_record(tmp_path, monkeypatch):
    cache = MetaCache(home=tmp_path)
    cache.put("Singles", "pikachu", battle(), index_entry())
    path = cache._path("Singles", "pikachu")
    original = path.read_bytes()
    def fail_replace(*args):
        raise OSError("simulated interrupted replacement")
    monkeypatch.setattr("src.battle_helper.meta_cache.os.replace", fail_replace)
    with pytest.raises(OSError):
        cache.put("Singles", "pikachu", battle(percent=20), index_entry())
    assert path.read_bytes() == original
    assert cache.get("Singles", "pikachu").status == "fresh"
