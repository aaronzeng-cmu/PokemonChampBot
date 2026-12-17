"""Score a doubles checkpoint on the policy casebook: live decisions where a model chose badly.

Each replayable case rebuilds its board through the live advisor path (``SwitchBattleStateMachine`` fed
team preview, battle-log lines and the decision menu, then ``SwitchPolicyAdvisor.recommend``) and reports
the probability the checkpoint puts on the case's bad and better plays. A check matches a candidate when
every listed slot part of its human command starts with the given text ("[MEGA] " ignored). Variants drop
log lines (e.g. the revealed Encore) to measure whether the model reacts to them.

  python scripts/eval_policy_casebook.py --checkpoint cluster_artifacts/md_tranche_v3_5m_spread_prio_seed0/final.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION  # noqa: E402
from src.cv_bridge.switch_live_advisor import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    DEFAULT_DEX_PATH,
    DEFAULT_TEAM_PATH,
    DEFAULT_TEAM_POOL_DIR,
    SwitchPolicyAdvisor,
    load_switch_team_pool,
)
from src.cv_bridge.switch_state_machine import (  # noqa: E402
    FrameObservation,
    SlotObservation,
    SwitchBattleStateMachine,
)

DEFAULT_CASEBOOK = ROOT / "config" / "selfplay" / f"{REGULATION.slug.replace('reg_', '')}_policy_casebook_v1.json"


def _slot(side: str, idx: int, entry: list | None) -> SlotObservation | None:
    if not entry:
        return None
    sp = entry[0]
    if side == "own":
        hp, mx = int(entry[1]), int(entry[2])
        return SlotObservation(
            slot_index=idx, side="own", species_id=sp, raw_species_id=sp, name=sp, hp=hp, max_hp=mx,
            hp_percent=100.0 * hp / mx, hp_bar_percent=None, hp_source="ally_fraction_ocr",
            species_confidence=1.0, species_confidence_kind="cnn_probability", card_present=True,
        )
    pct = float(entry[1])
    return SlotObservation(
        slot_index=idx, side="opp", species_id=sp, raw_species_id=sp, name=sp, hp=None, max_hp=None,
        hp_percent=pct, hp_bar_percent=pct, hp_source="enemy_percent_ocr",
        species_confidence=1.0, species_confidence_kind="cnn_probability", card_present=True,
    )


def _frame(t: float, screen: str, **kw: Any) -> FrameObservation:
    return FrameObservation(t_s=t, physical_screen=screen, state_confidence=1.0, template_match="casebook", **kw)


def _menu(t: float, menu: dict) -> FrameObservation:
    own, opp = menu["own"], menu["opp"]
    return _frame(
        t, "TURN_DECISION",
        own_slots=(_slot("own", 0, own[0]), _slot("own", 1, own[1] if len(own) > 1 else None)),
        opp_slots=(_slot("opp", 0, opp[0]), _slot("opp", 1, opp[1] if len(opp) > 1 else None)),
    )


def build_case(case: dict, pool, dex: dict, drop: list[str] | None = None) -> tuple[SwitchBattleStateMachine, Any]:
    entry = pool.set_active(case["team_id"])
    sm = SwitchBattleStateMachine(entry.own_specs, dex)
    for t in (10.0, 11.0):
        sm.ingest(_frame(t, "TEAM_PREVIEW", tp_enemy_slots=case["enemy_preview"], tp_own_selected=case["own_selection"]))
    names = " and ".join(sm.own_by_id[s].species for s in case["leads"])
    sm.ingest(_frame(20.0, "ANIMATION", log_text=f"Go! {names}!"))
    sm.ingest(_menu(30.0, case.get("turn1_menu") or case["menu"]))
    t = 40.0
    for line in case.get("logs", []):
        if drop and any(d in line for d in drop):
            continue
        sm.ingest(_frame(t, "ANIMATION", log_text=line))
        t += 6.0  # the tracker merges an identical boost line repeated within 5 s
    sm.ingest(_menu(t + 10.0, case["menu"]))
    st = case.get("state") or {}
    for sp in st.get("own_fainted", []):
        sm.own_fainted.add(sp)
        sm.own_hp[sp] = (0, sm.own_by_id[sp].max_hp)
    sm.own_turns_on_field.update(st.get("own_turns_on_field", {}))
    return sm, entry


def _matches(human: str, parts: dict[str, str]) -> bool:
    got = [p.strip().replace("[MEGA] ", "") for p in human.split("|")]
    return all(int(i) < len(got) and got[int(i)].startswith(txt.replace("[MEGA] ", "")) for i, txt in parts.items())


def score(rec: dict, checks: list[dict]) -> dict[str, float]:
    return {
        c["name"]: round(sum(x["prob"] for x in rec["candidates"] if _matches(x["human"], c["parts"])), 4)
        for c in checks
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    ap.add_argument("--casebook", type=Path, default=DEFAULT_CASEBOOK)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    book = json.loads(args.casebook.read_text(encoding="utf-8"))
    dex = json.loads(DEFAULT_DEX_PATH.read_text(encoding="utf-8"))
    pool = load_switch_team_pool(DEFAULT_TEAM_PATH, DEFAULT_TEAM_POOL_DIR, DEFAULT_DEX_PATH)
    adv = SwitchPolicyAdvisor(args.checkpoint)
    results: dict[str, Any] = {"checkpoint": str(args.checkpoint), "model_param_sha256": adv.model_param_sha256,
                               "casebook": str(args.casebook), "cases": {}}
    for case in book["cases"]:
        if not case.get("replay"):
            continue
        rc = case["replay"]
        sm, entry = build_case(rc, pool, dex)
        rec = adv.recommend(sm, entry.packed_team, "TURN_DECISION", top_k=100_000)
        if not rec.get("ok"):
            results["cases"][case["id"]] = {"error": rec.get("reason")}
            continue
        row: dict[str, Any] = {"win_prob_pct": rec["win_prob_pct"], "top": rec["top_human"], "checks": score(rec, rc["checks"])}
        for var in rc.get("variants", []):
            sm_v, entry_v = build_case(rc, pool, dex, drop=var["drop_logs_containing"])
            rec_v = adv.recommend(sm_v, entry_v.packed_team, "TURN_DECISION", top_k=100_000)
            row[f"variant:{var['name']}"] = score(rec_v, rc["checks"])
        results["cases"][case["id"]] = row
        print(f"{case['id']}: top={row['top']}  {row['checks']}" + "".join(
            f"  [{k}] {v}" for k, v in row.items() if k.startswith("variant:")), flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
