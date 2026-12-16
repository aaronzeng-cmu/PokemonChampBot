"""Play one authenticated test battle over the public HTTP API."""
import argparse
import json
import random
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def request(base, path, *, body=None, headers=None, html=False, status=200):
    data = json.dumps(body).encode() if body is not None else None
    req = Request(base + path, data=data, headers={"Content-Type": "application/json"})
    for name, value in (headers or {}).items():
        req.add_unredirected_header(name, value)
    with urlopen(req, timeout=60) as response:
        if response.status != status:
            raise ValueError(f"{path} returned HTTP {response.status}, expected {status}")
        if html:
            if response.headers.get_content_type() != "text/html":
                raise ValueError("Replay response has the wrong content type")
            return response.read().decode("utf-8")
        return json.load(response)


def smoke(base, admin_token, max_turns, kind="standard"):
    if not admin_token.strip() or max_turns < 0:
        raise ValueError("An admin token and a nonnegative turn limit are required")
    base = base.rstrip("/")
    health = request(base, "/api/health")
    if health.get("ok") is not True:
        raise ValueError("Health check failed")
    config = request(base, "/api/config")
    dex = request(base, "/api/dex?lang=ja")
    if config["format_id"] != health["format_id"] or dex["lang"] != "ja" or not dex["species"]:
        raise ValueError("Unexpected configuration or Japanese dex")
    team = random.choice(config["pool_teams"])
    model = next(m for m in config["models"] if m["kind"] == kind)
    created = request(base, "/api/battles", status=201, headers={"X-Admin-Token": admin_token},
                      body={"team_id": team["team_id"], "model_version": model["model_version"], "is_test": True,
                            "sheet_mode": "ots"})
    battle = created["battle"]
    if battle["is_test"] is not True:
        raise ValueError("Server did not mark this battle as a test")
    path = "/api/battles/" + battle["battle_id"]
    player = {"X-Player-Token": created["player_token"], "X-Admin-Token": admin_token}
    decisions = 0
    while battle["status"] == "active" and battle["turn"] < max_turns:
        ui = battle["ui"]
        choice = ({"order": random.choice(ui["preview_orders"])} if ui["phase"] == "preview" else
                  {"command_index": random.choice(ui["joint_options"])["index"]})
        battle = request(base, path + "/action", headers=player,
                         body={"decision_id": ui["decision_id"], "log_since": battle["log_total"], **choice})
        decisions += 1
    if battle["status"] == "active":
        battle = request(base, path + "/forfeit", body={}, headers=player)
    if battle["status"] != "terminal" or battle["is_test"] is not True:
        raise ValueError("Test battle did not finish")
    replay = request(base, path + "/replay", html=True)
    if "battle-log-data" not in replay or battle["battle_id"] not in replay:
        raise ValueError("Replay did not contain the battle log and ID")
    return {"ok": True, "health": health["ok"], "format_id": config["format_id"], "dex_lang": dex["lang"],
            "battle_id": battle["battle_id"], "is_test": battle["is_test"], "status": battle["status"],
            "terminal_reason": battle["terminal_reason"], "turn": battle["turn"], "decisions": decisions,
            "replay": path + "/replay"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--admin-token", required=True)
    parser.add_argument("--max-turns", type=int, default=60)
    parser.add_argument("--kind", choices=("standard", "expert"), default="standard")
    args = parser.parse_args()
    try:
        print(json.dumps(smoke(args.base, args.admin_token, args.max_turns, args.kind)))
    except (HTTPError, OSError, ValueError, KeyError, IndexError, StopIteration) as exc:
        print(json.dumps({"ok": False, "error": str(exc)}))
        raise SystemExit(1)
