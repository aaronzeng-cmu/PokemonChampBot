"""Live refresh is queued off analysis and honors persistent cache state."""

import threading

from config.regulation import REGULATION
from src.battle_helper.meta_cache import MetaCache
from src.battle_helper.providers.champions_battle_data import load_champions_battle_data
from src.battle_helper.meta_refresh import MetaRefreshCoordinator, api_format
from src.battle_helper.upstream_data import FetchError, UpstreamClient


def index():
    return {"generatedAt": "2026-09-26T00:00:00Z", "pokemon": [
        {"name": "Pikachu", "showdownId": "pikachu", "battleDataCsvs": [
            {"season": "Current", "format": "Singles"},
            {"season": "Current", "format": "Doubles"}]}]}


def battle(fmt):
    return {"pokemon": "Pikachu", "showdownId": "pikachu", "format": fmt,
            "season": "Current", "source": f"battle_data/{fmt}/Pikachu.csv",
            "rows": [{"category": "stat_points", "percentage_value": 20.0, "rank": 1,
                      "hp_points": 2, "attack_points": 0, "defense_points": 0,
                      "sp_atk_points": 32, "sp_def_points": 0, "speed_points": 32}]}


def factory(calls):
    def make(cancel):
        def transport(url, timeout, limit):
            calls.append(url)
            return index() if url.endswith("index") else battle(url.split("/battle/")[1].split("/")[0])
        return UpstreamClient(transport=transport, delay=0, cancel=cancel)
    return make


def test_construction_offline_and_replay_paths_never_fetch(tmp_path):
    calls = []
    cache = MetaCache(home=tmp_path)
    coordinator = MetaRefreshCoordinator(cache=cache, client_factory=factory(calls), offline=True)
    coordinator.activate_format(REGULATION.singles_format, imported=["Pikachu"])
    coordinator.queue_observed(REGULATION.singles_format, ["Pikachu"])
    assert calls == [] and coordinator.close()
    assert api_format(REGULATION.doubles_format) == "Doubles"


def test_cold_then_warm_restart_and_format_partition(tmp_path):
    calls, events = [], []
    done = threading.Event()
    def on_event(event):
        events.append(event)
        if event.phase == "updated" and event.species_id == "pikachu":
            done.set()
    cache = MetaCache(home=tmp_path)
    coordinator = MetaRefreshCoordinator(cache=cache, client_factory=factory(calls), on_event=on_event)
    assert calls == []  # constructing the coordinator is offline
    coordinator.activate_format(REGULATION.singles_format, imported=["Pikachu"])
    assert done.wait(3)
    assert coordinator.close()
    assert cache.get("Singles", "pikachu").status == "fresh"
    assert cache.get("Doubles", "pikachu").status == "missing"
    assert len(calls) == 2
    calls.clear()
    warm_done = threading.Event()
    warm = MetaRefreshCoordinator(cache=MetaCache(home=tmp_path), client_factory=factory(calls),
                                  on_event=lambda event: warm_done.set() if event.species_id == "pikachu" else None)
    warm.activate_format(REGULATION.singles_format)
    assert warm_done.wait(3)
    assert warm.close() and calls == []
    calls.clear()
    doubles_done = threading.Event()
    doubles = MetaRefreshCoordinator(cache=MetaCache(home=tmp_path), client_factory=factory(calls),
                                     on_event=lambda event: doubles_done.set() if event.phase == "updated" and event.species_id == "pikachu" else None)
    doubles.activate_format(REGULATION.doubles_format, imported=["pikachu"])
    assert doubles_done.wait(3)
    assert doubles.close()
    assert calls == ["https://championsbattledata.com/api/battle/Doubles/pikachu"]
    assert cache.get("Singles", "pikachu").status == "fresh"
    assert cache.get("Doubles", "pikachu").status == "fresh"


def test_partial_failure_retains_true_age_and_persists_cooldown(tmp_path):
    now = [1000000.0]
    cache = MetaCache(home=tmp_path, now=lambda: now[0])
    cache.put_index(index())
    cache.put("Singles", "pikachu", battle("Singles"), index()["pokemon"][0])
    original = cache.get("Singles", "pikachu").retrieved_at
    now[0] += 25 * 3600
    calls = []
    def make(cancel):
        def transport(url, timeout, limit):
            calls.append(url)
            raise FetchError("HTTP 429", retry_after=600)
        return UpstreamClient(transport=transport, delay=0, cancel=cancel)
    coordinator = MetaRefreshCoordinator(cache=cache, client_factory=make)
    coordinator._refresh_species(make(threading.Event()), "Singles", "pikachu")
    assert cache.get("Singles", "pikachu").status == "stale"
    assert cache.get("Singles", "pikachu").retrieved_at == original
    assert cache.cooldown_until("Singles", "pikachu") == now[0] + 600
    reopened = MetaRefreshCoordinator(cache=MetaCache(home=tmp_path, now=lambda: now[0]), client_factory=make)
    reopened._refresh_species(make(threading.Event()), "Singles", "pikachu")
    assert len(calls) == 1


def test_missing_format_negative_caches_without_request(tmp_path):
    cache = MetaCache(home=tmp_path)
    cache.put_index({"pokemon": [{"name": "Pikachu", "showdownId": "pikachu",
                                   "battleDataCsvs": [{"season": "Current", "format": "Singles"}]}]})
    calls = []
    coordinator = MetaRefreshCoordinator(cache=cache, client_factory=factory(calls))
    coordinator._refresh_species(factory(calls)(threading.Event()), "Doubles", "pikachu")
    assert cache.get("Doubles", "pikachu").status == "negative"
    assert calls == []


def test_interprocess_claim_avoids_duplicate_request(tmp_path):
    cache = MetaCache(home=tmp_path)
    cache.put_index(index())
    calls = []
    assert cache.claim("Singles", "pikachu")
    other = MetaRefreshCoordinator(cache=MetaCache(home=tmp_path), client_factory=factory(calls))
    other._refresh_species(factory(calls)(threading.Event()), "Singles", "pikachu")
    assert calls == []
    cache.release("Singles", "pikachu")


def test_default_loader_reads_user_cache_by_format_without_hosted_server(tmp_path, monkeypatch):
    monkeypatch.setenv("BATTLE_HELPER_HOME", str(tmp_path))
    monkeypatch.setenv("BATTLE_HELPER_SERVER_URL", "https://unused.example")
    cache = MetaCache(home=tmp_path)
    cache.put("Singles", "pikachu", battle("Singles"), index()["pokemon"][0])
    singles = load_champions_battle_data(battle_format="Singles")
    assert singles is not None and singles.format == "Singles"
    assert singles.get("pikachu").has_spreads
    assert load_champions_battle_data(battle_format="Doubles") is None


def test_shutdown_interrupts_retry_wait(tmp_path):
    cache = MetaCache(home=tmp_path)
    cache.put_index(index())
    entered = threading.Event()
    def make(cancel):
        def transport(url, timeout, limit):
            entered.set()
            raise FetchError("HTTP 429", retry_after=20)
        return UpstreamClient(transport=transport, delay=0, cancel=cancel)
    coordinator = MetaRefreshCoordinator(cache=cache, client_factory=make)
    coordinator.activate_format(REGULATION.singles_format, imported=["pikachu"])
    assert entered.wait(3)
    assert coordinator.close(timeout=2)
