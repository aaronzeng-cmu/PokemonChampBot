"""The policy casebook's replayable cases still rebuild through the advisor, and every check names an action
the model can take (so a future checkpoint is scored on the intended board)."""

from __future__ import annotations

import json

from scripts.eval_policy_casebook import DEFAULT_CASEBOOK, _matches, build_case
from src.cv_bridge.switch_live_advisor import (
    DEFAULT_DEX_PATH,
    DEFAULT_TEAM_PATH,
    DEFAULT_TEAM_POOL_DIR,
    SwitchPolicyAdvisor,
    load_switch_team_pool,
)


def test_casebook_cases_rebuild_and_checks_are_legal_actions():
    book = json.loads(DEFAULT_CASEBOOK.read_text(encoding="utf-8"))
    dex = json.loads(DEFAULT_DEX_PATH.read_text(encoding="utf-8"))
    pool = load_switch_team_pool(DEFAULT_TEAM_PATH, DEFAULT_TEAM_POOL_DIR, DEFAULT_DEX_PATH)
    adv = SwitchPolicyAdvisor()
    replayable = [c for c in book["cases"] if c.get("replay")]
    assert len(replayable) >= 5
    for case in replayable:
        rc = case["replay"]
        sm, entry = build_case(rc, pool, dex)
        assert sm.own_actives == [s[0] for s in rc["menu"]["own"]], case["id"]
        assert sm.opp_actives == [s[0] for s in rc["menu"]["opp"]], case["id"]
        rec = adv.recommend(sm, entry.packed_team, "TURN_DECISION", top_k=100_000)
        assert rec["ok"], case["id"]
        for chk in rc["checks"]:
            assert any(_matches(c["human"], chk["parts"]) for c in rec["candidates"]), (case["id"], chk["name"])
