"""The direct API client has no implicit I/O and rejects poisoned rows."""

import threading

import pytest

from src.battle_helper.upstream_data import (
    FetchCancelled, FetchError, UpstreamClient, _finite_json, _retry_after, default_transport, normalize_battle,
    parse_battle_rows, validate_battle, validate_index,
)


def battle(fmt="Singles", species="pikachu"):
    return {"pokemon": "Pikachu", "showdownId": species, "format": fmt,
            "season": "Current", "source": f"battle_data/{fmt}/Pikachu.csv",
            "rows": [{"category": "move", "name": "Thunderbolt", "percentage_value": 90.5, "rank": 1},
                     {"category": "stat_points", "percentage_value": 8.5, "rank": 1,
                      "hp_points": 2, "attack_points": 0, "defense_points": 0,
                      "sp_atk_points": 32, "sp_def_points": 0, "speed_points": 32}]}


def index():
    return {"pokemon": [{"name": "Pikachu", "showdownId": "pikachu",
                          "battleDataCsvs": [{"season": "Current", "format": "Singles"}]}]}


def test_client_paths_identity_and_normalization():
    urls = []
    def transport(url, timeout, limit):
        urls.append(url)
        return index() if url.endswith("index") else battle()
    client = UpstreamClient(transport=transport, delay=0)
    assert client.index()["pokemon"][0]["showdownId"] == "pikachu"
    result = client.battle("Singles", "pikachu")
    normalized = normalize_battle(result, index()["pokemon"][0], "Singles", "pikachu")
    assert normalized["moves"][0]["percent"] == 90.5
    assert normalized["spreads"][0]["percent"] == 8.5
    assert urls == ["https://championsbattledata.com/api/index",
                    "https://championsbattledata.com/api/battle/Singles/pikachu"]


@pytest.mark.parametrize("change", [
    {"format": "Doubles"}, {"showdownId": "raichu"}, {"rows": {}},
    {"rows": [{"category": "move", "name": "Thunderbolt", "percentage_value": float("nan"), "rank": 1}]},
    {"rows": [{"category": "stat_points", "percentage_value": 4, "rank": 1,
               "hp_points": 33, "attack_points": 0, "defense_points": 0,
               "sp_atk_points": 0, "sp_def_points": 0, "speed_points": 0}]},
])
def test_rejects_wrong_identity_and_nested_data(change):
    payload = battle()
    payload.update(change)
    with pytest.raises(ValueError):
        validate_battle(payload, "Singles", "pikachu")


def test_json_and_index_validation():
    with pytest.raises(ValueError):
        _finite_json(b'{"x": NaN}')
    with pytest.raises(ValueError):
        validate_index({"pokemon": [{"name": "Pikachu", "battleDataCsvs": [None]}]})
    with pytest.raises(ValueError):
        parse_battle_rows([{"category": "move", "name": "A", "percentage_value": 101, "rank": 1}])


def test_retry_after_and_permanent_error():
    calls, waits = [], []
    def transport(url, timeout, limit):
        calls.append(url)
        if len(calls) == 1:
            raise FetchError("HTTP 429", retry_after=3)
        return index()
    client = UpstreamClient(transport=transport, delay=0, wait=lambda n: waits.append(n) or False)
    client.index()
    assert len(calls) == 2 and waits == [3]
    calls.clear()
    client = UpstreamClient(transport=lambda *a: (_ for _ in ()).throw(FetchError("HTTP 404", permanent=True)),
                            delay=0, wait=lambda n: calls.append(n) or False)
    with pytest.raises(FetchError, match="404"):
        client.index()
    assert calls == []


def test_cancellation_interrupts_wait():
    cancel = threading.Event()
    def transport(*args):
        raise FetchError("HTTP 429", retry_after=30)
    def wait(seconds):
        cancel.set()
        return True
    client = UpstreamClient(transport=transport, cancel=cancel, wait=wait, delay=0)
    with pytest.raises(FetchCancelled):
        client.index()


def test_https_and_routes_only():
    with pytest.raises(ValueError):
        UpstreamClient(base="http://championsbattledata.com")
    client = UpstreamClient(transport=lambda *a: battle(), delay=0)
    with pytest.raises(ValueError):
        client.battle("Singles", "pikachu", route="../other")
    with pytest.raises(ValueError):
        client.battle("Other", "pikachu")


def test_transport_enforces_response_cap(monkeypatch):
    class Response:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self, count): return b"x" * count
    class Opener:
        def open(self, *args, **kwargs): return Response()
    monkeypatch.setattr("src.battle_helper.upstream_data.urllib.request.build_opener", lambda *args: Opener())
    with pytest.raises(FetchError, match="size limit"):
        default_transport("https://championsbattledata.com/api/index", 2, 10)


def test_retry_after_seconds_and_date():
    assert _retry_after("17", 0) == 17
    assert _retry_after("Thu, 01 Jan 1970 00:00:20 GMT", 10) == 10
