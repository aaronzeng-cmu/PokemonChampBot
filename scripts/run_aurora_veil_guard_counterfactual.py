"""Counterfactual for the temporary no-Snow Aurora Veil guard in ``SwitchPolicyAdvisor``.

Replays recorded Switch sessions (cached ``FrameObservation`` streams, decoded once with the replay
evaluator) through ``SwitchBattleStateMachine``. At every newly issued TURN_DECISION where an
active ally knows Aurora Veil it asks the policy (``--checkpoint``) for the full action distribution under
four variants: Snow on / off in the observation x guard on / off. It also records what the typed
field tracker and the legacy string tracker believed, and what the field ticker showed that turn.

Writes ``docs/evidence/switch-aurora-veil-guard-counterfactual-v1.json``.

    python scripts/run_aurora_veil_guard_counterfactual.py
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from src.cv_bridge.switch_live_advisor import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    DEFAULT_DEX_PATH,
    DEFAULT_TEAM_PATH,
    SwitchPolicyAdvisor,
    load_own_team_from_export,
    to_id,
)
from src.cv_bridge.switch_state_machine import SwitchBattleStateMachine  # noqa: E402

DEFAULT_INVENTORY = ROOT / "tests/fixtures/switch_advisor/session_inventory.json"
DEFAULT_CACHE_DIR = ROOT / "build/switch_obs_cache"
DEFAULT_OUT = ROOT / "docs/evidence/switch-aurora-veil-guard-counterfactual-v1.json"
LABEL_FILES = (
    ROOT / "tests/fixtures/switch_advisor/labeled_decisions_v1.json",
    ROOT / "tests/fixtures/switch_advisor/labeled_acceptance_v1.json",
    ROOT / "tests/fixtures/switch_advisor/labeled_acceptance_v2.json",
)
# Every recording made with the Mega Froslass team (teams/reg_md_team.txt); later sessions ran the
# alternate Registeel/Floette team, which has no Aurora Veil user.
FROSLASS_SESSIONS = (
    "20261204_103930_live_b1",
    "20261204_232919_live_b2",
    "20261205_003100_live_b3",
    "20261205_005048_live_b4",
    "20261205_104134_live_b5_b6",
    "20261206_010347_live_b7",
    "20261206_033713_live_b8",
    "20261206_102458_live_b9",
)
SNOW_NAMES = ("snow", "hail", "snowscape")

# Thresholds written before the first run. A 3-session preview showed that "Aurora Veil with Snow absent"
# also counts turn-1 Mega Froslass + Aurora Veil, which works (Mega Evolution sets Snow first), so the rule
# is applied to the probability of an Aurora Veil that would fail.
DECISION_RULE = {
    "failing_aurora_veil": (
        "Aurora Veil while own Veil is already up, or with no Snow when the user cannot Mega Evolve into "
        "Snow Warning this turn (with Mega available, only the non-Mega Aurora Veil fails)"
    ),
    "drop_guard_if": [
        "with the guard off, a failing Aurora Veil is the top-1 command in 0 decisions, both on the tracked state "
        "and with Snow removed from the observation",
        "and failing Aurora Veil mass is below 0.05 on average and below 0.20 at maximum in those variants",
        "and the typed tracker's Snow state agrees with the labels/ticker on every Aurora Veil decision where they show weather",
    ],
    "otherwise": "keep the guard (with its Mega exception fixed)",
}


def _ensure_cache(session: dict[str, Any], cache: Path, advisor: SwitchPolicyAdvisor, dex: dict[str, Any]) -> None:
    """Decode the session once with the replay evaluator so caches match its format exactly."""
    if cache.exists():
        return
    import evaluate_switch_advisor_replay as ev  # noqa: E402
    from src.cv_bridge.perception import PerceptionModule  # noqa: E402

    perc = PerceptionModule(ocr_enabled=True, ocr_gpu=True)
    cfg = {
        "session_id": session["session_id"],
        "split": session.get("split", "dev"),
        "video_file": session["video_file"],
        "team_file": str(DEFAULT_TEAM_PATH.relative_to(ROOT)).replace("\\", "/"),
        "battles": [],
        "dense_probe_windows": [],
    }
    ev.evaluate_session(cfg, perc, advisor, dex, base_hz=1.0, obs_cache_path=cache)


def _labels_by_session() -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for f in LABEL_FILES:
        if not f.exists():
            continue
        data = json.loads(f.read_text(encoding="utf-8"))
        for s in data["sessions"]:
            for b in s["battles"]:
                for d in b["decisions"]:
                    out[s["session_id"]].append({"battle": b["battle_index"], **d})
    return out


def _label_weather(labels: list[dict[str, Any]], t_s: float) -> tuple[bool, str | None, str | None]:
    for d in labels:
        if float(d["start_s"]) - 1.0 <= t_s <= float(d["end_s"]) + 1.0 and "weather" in (d.get("field") or {}):
            return True, d["field"]["weather"], d["decision_id"]
    return False, None, None


def _is_snow(w: str | None) -> bool:
    return str(w or "").lower() in SNOW_NAMES


def _slot_av(cmd: str, av_slot: int, av_move_no: int) -> tuple[bool, bool]:
    """(uses Aurora Veil, with Mega) for the Aurora Veil user's part of a joint command."""
    parts = [p.strip() for p in cmd.split(",")]
    if av_slot >= len(parts):
        return False, False
    toks = parts[av_slot].split()
    uses = len(toks) >= 2 and toks[0] == "move" and toks[1].isdigit() and int(toks[1]) == av_move_no
    return uses, uses and "mega" in toks


def _fails(uses: bool, mega: bool, *, snow: bool, veil_up: bool, can_mega_snow: bool) -> bool:
    if not uses:
        return False
    if veil_up:
        return True
    if snow:
        return False
    return not (can_mega_snow and mega)


def _av_marginals(
    rec: dict[str, Any], av_slot: int, av_move_no: int, *, snow: bool, veil_up: bool, can_mega_snow: bool
) -> dict[str, Any]:
    p_av = p_av_no_mega = p_fail = 0.0
    for c in rec["candidates"]:
        uses, mega = _slot_av(c["command"], av_slot, av_move_no)
        if not uses:
            continue
        p = float(c["prob"])
        p_av += p
        if not mega:
            p_av_no_mega += p
        if _fails(uses, mega, snow=snow, veil_up=veil_up, can_mega_snow=can_mega_snow):
            p_fail += p
    top = rec["candidates"][:3]
    top1_uses, top1_mega = _slot_av(top[0]["command"], av_slot, av_move_no) if top else (False, False)
    return {
        "p_aurora_veil": round(p_av, 4),
        "p_aurora_veil_without_mega": round(p_av_no_mega, 4),
        "p_failing_aurora_veil": round(p_fail, 4),
        "top1_command": top[0]["command"] if top else None,
        "top1_human": top[0]["human"] if top else None,
        "top1_prob": top[0]["prob"] if top else None,
        "top1_uses_aurora_veil": top1_uses,
        "top1_failing_aurora_veil": _fails(
            top1_uses, top1_mega, snow=snow, veil_up=veil_up, can_mega_snow=can_mega_snow
        ),
        "aurora_veil_in_top3": any(_slot_av(c["command"], av_slot, av_move_no)[0] for c in top),
        "win_prob_pct": rec.get("win_prob_pct"),
    }


def _mega_abilities(advisor: SwitchPolicyAdvisor, spec: Any) -> list[str]:
    mega_entry = advisor.dex.get("species", {}).get(f"{spec.species_id}mega") or {}
    raw_abs = mega_entry.get("abilities") or []
    return [str(v) for v in (raw_abs.values() if isinstance(raw_abs, dict) else raw_abs)]


def _guard_would_block(
    sm: SwitchBattleStateMachine, advisor: SwitchPolicyAdvisor, spec: Any, actives: list[Any], *, as_designed: bool
) -> bool:
    """The guard condition in ``SwitchPolicyAdvisor.recommend``.

    ``as_designed=False`` mirrors the guard as deployed until Dec 7 (it compared "snow warning" with dex ids
    such as "snowwarning", which never matched); ``as_designed=True`` compares ids, as the advisor now does.
    The committed evidence (switch-aurora-veil-guard-counterfactual-v1.json) was produced before that fix,
    so its guard_on variants show the old guard.
    """
    snow_active = _is_snow(sm.weather)
    veil_up = "Aurora Veil" in sm.own_side_conditions
    ally_has_snow_move = any(
        m is not None and any(mv in ("snowscape", "hail", "chillyreception") for mv in m.move_ids) for m in actives
    )
    can_mega_snow = False
    if spec.can_mega and not sm.own_mega_used:
        abilities = _mega_abilities(advisor, spec)
        if as_designed:
            can_mega_snow = "snowwarning" in [to_id(a) for a in abilities]
        else:
            can_mega_snow = "snow warning" in [a.lower() for a in abilities]
    return veil_up or (not snow_active and not can_mega_snow and not ally_has_snow_move)


def run_session(
    session: dict[str, Any],
    cache: Path,
    advisor: SwitchPolicyAdvisor,
    dex: dict[str, Any],
    labels: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    own_specs, packed = load_own_team_from_export(DEFAULT_TEAM_PATH, DEFAULT_DEX_PATH)
    sm = SwitchBattleStateMachine(own_specs, dex)
    legacy_sm = SwitchBattleStateMachine(own_specs, dex)
    legacy_sm.typed_field_events = False
    frames = pickle.loads(cache.read_bytes())["frames"]

    # Ticker readings per (battle, turn) from the typed tracker's own turn counter.
    ticker: dict[tuple[int, int], set[tuple[str, str, int | None]]] = defaultdict(set)
    decisions: list[dict[str, Any]] = []
    flips = {"typed": 0, "legacy": 0}
    prev_w = {"typed": None, "legacy": None}
    for t_s, _bundle, obs, _cv in frames:
        snap = sm.ingest(obs)
        legacy_sm.ingest(obs)
        for key, m in (("typed", sm), ("legacy", legacy_sm)):
            if m.weather != prev_w[key]:
                flips[key] += 1
                prev_w[key] = m.weather
        if obs.field_banner and obs.physical_screen == "TURN_DECISION":
            fb = obs.field_banner
            ticker[(sm.battle_index, sm.turn)].add((str(fb.get("kind")), str(fb.get("name")), fb.get("turns_left")))
        if not (snap.should_recommend and snap.recommend_phase == "TURN_DECISION"):
            continue
        actives = [
            sm.own_by_id.get(s.species_id) if (s.has_occupant and s.species_id not in sm.own_fainted) else None
            for s in sm.own_slots
        ]
        av_slot = next(
            (i for i, m in enumerate(actives) if m is not None and "auroraveil" in m.move_ids),
            None,
        )
        if av_slot is None:
            continue
        spec = actives[av_slot]
        av_move_no = spec.move_ids.index("auroraveil") + 1
        decisions.append({
            "t_s": round(float(t_s), 2),
            "battle_index": sm.battle_index,
            "turn": sm.turn,
            "decision_rev": snap.decision_rev,
            "actives": [m.species_id if m else None for m in actives],
            "aurora_veil_slot": av_slot,
            "own_mega_used": sm.own_mega_used,
            "_state": {
                "weather": sm.weather,
                "terrain": sm.terrain,
                "trick_room": sm.trick_room,
                "own_side_conditions": sorted(sm.own_side_conditions),
                "opp_side_conditions": sorted(sm.opp_side_conditions),
                "field_effects": sm.field_tracker.snapshot(sm.turn),
                "legacy_weather": legacy_sm.weather,
                "legacy_own_side_conditions": sorted(legacy_sm.own_side_conditions),
            },
            "_spec": spec,
            "_actives": actives,
            "_av_move_no": av_move_no,
        })
        # Evaluate now, while the state machine holds this decision's state.
        d = decisions[-1]
        veil_up = "Aurora Veil" in sm.own_side_conditions
        can_mega_snow = bool(
            spec.can_mega
            and not sm.own_mega_used
            and "snowwarning" in [to_id(a) for a in _mega_abilities(advisor, spec)]
        )
        d["own_veil_up"] = veil_up
        d["can_mega_into_snow_warning"] = can_mega_snow
        d["guard_blocks_as_tracked"] = _guard_would_block(sm, advisor, spec, actives, as_designed=False)
        d["guard_as_designed_blocks_as_tracked"] = _guard_would_block(sm, advisor, spec, actives, as_designed=True)
        variants: dict[str, Any] = {}
        saved_weather = sm.weather
        saved_guard = advisor.aurora_veil_guard
        # "no_snow" keeps any other tracked weather (e.g. Sandstorm) and only removes Snow.
        no_snow_val = None if _is_snow(saved_weather) else saved_weather
        try:
            for w_key, w_val in (("as_tracked", saved_weather), ("snow", "Snow"), ("no_snow", no_snow_val)):
                for g_key, g_val in (("guard_on", True), ("guard_off", False)):
                    sm.weather = w_val
                    advisor.aurora_veil_guard = g_val
                    rec = advisor.recommend(sm, packed, "TURN_DECISION", top_k=100_000)
                    if not rec.get("ok"):
                        variants[f"{w_key}|{g_key}"] = {"ok": False, "reason": rec.get("reason")}
                        continue
                    variants[f"{w_key}|{g_key}"] = _av_marginals(
                        rec, av_slot, av_move_no, snow=_is_snow(w_val), veil_up=veil_up, can_mega_snow=can_mega_snow
                    )
        finally:
            sm.weather = saved_weather
            advisor.aurora_veil_guard = saved_guard
        d["variants"] = variants

    out: list[dict[str, Any]] = []
    for d in decisions:
        tick = sorted(ticker.get((d["battle_index"], d["turn"]), set()), key=lambda x: (x[0], x[1]))
        tick_weather = sorted({n for k, n, _ in tick if k == "weather"})
        has_label, label_w, label_id = _label_weather(labels, d["t_s"])
        st = d.pop("_state")
        for k in ("_spec", "_actives", "_av_move_no"):
            d.pop(k, None)
        typed_snow = _is_snow(st["weather"])
        legacy_snow = _is_snow(st["legacy_weather"])
        truth_snow: bool | None = None
        truth_src = None
        if has_label:
            truth_snow, truth_src = _is_snow(label_w), f"label:{label_id}"
        elif tick_weather:
            truth_snow, truth_src = any(_is_snow(w) for w in tick_weather), "ticker"
        out.append({
            **d,
            "session_id": session["session_id"],
            "tracked": st,
            "ticker_this_turn": [{"kind": k, "name": n, "turns_left": left} for k, n, left in tick],
            "snow_truth": truth_snow,
            "snow_truth_source": truth_src,
            "typed_snow_correct": None if truth_snow is None else (typed_snow == truth_snow),
            "legacy_snow_correct": None if truth_snow is None else (legacy_snow == truth_snow),
        })
    return out, {"session_id": session["session_id"], "frames": len(frames), "weather_changes": flips}


def _summary(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    vals = [r["variants"].get(key) for r in rows]
    vals = [v for v in vals if v and v.get("p_aurora_veil") is not None]
    if not vals:
        return {"n": 0}
    ps = [v["p_aurora_veil"] for v in vals]
    pf = [v["p_failing_aurora_veil"] for v in vals]
    return {
        "n": len(vals),
        "top1_aurora_veil": sum(1 for v in vals if v["top1_uses_aurora_veil"]),
        "top1_failing_aurora_veil": sum(1 for v in vals if v["top1_failing_aurora_veil"]),
        "aurora_veil_in_top3": sum(1 for v in vals if v["aurora_veil_in_top3"]),
        "p_aurora_veil_mean": round(sum(ps) / len(ps), 4),
        "p_aurora_veil_max": round(max(ps), 4),
        "p_aurora_veil_without_mega_mean": round(sum(v["p_aurora_veil_without_mega"] for v in vals) / len(vals), 4),
        "p_failing_aurora_veil_mean": round(sum(pf) / len(pf), 4),
        "p_failing_aurora_veil_max": round(max(pf), 4),
    }


def _guard_effect(r: dict[str, Any]) -> str | None:
    """Why the deployed guard changed the top-1 command at this decision (None: it did not)."""
    on = r["variants"].get("as_tracked|guard_on", {})
    off = r["variants"].get("as_tracked|guard_off", {})
    if on.get("top1_command") == off.get("top1_command"):
        return None
    if off.get("top1_failing_aurora_veil"):
        return "blocked_failing_aurora_veil"
    if off.get("top1_uses_aurora_veil"):
        return "blocked_working_aurora_veil"
    return "mask_side_effect"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inventory", type=Path, default=DEFAULT_INVENTORY)
    ap.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--sessions", nargs="*", default=list(FROSLASS_SESSIONS))
    args = ap.parse_args()

    inv = json.loads(args.inventory.read_text(encoding="utf-8"))
    by_id = {s["session_id"]: s for s in inv["sessions"]}
    dex = json.loads(DEFAULT_DEX_PATH.read_text(encoding="utf-8"))
    advisor = SwitchPolicyAdvisor(args.checkpoint, DEFAULT_DEX_PATH, device="cpu")
    labels = _labels_by_session()

    rows: list[dict[str, Any]] = []
    sess_meta: list[dict[str, Any]] = []
    for sid in args.sessions:
        sess = by_id[sid]
        cache = args.cache_dir / f"{sid}.pkl"
        _ensure_cache(sess, cache, advisor, dex)
        r, meta = run_session(sess, cache, advisor, dex, labels.get(sid, []))
        rows.extend(r)
        sess_meta.append({**meta, "aurora_veil_decisions": len(r)})
        print(f"[av-cf] {sid}: {len(r)} Aurora Veil decisions", flush=True)

    no_snow_truth = [r for r in rows if r["snow_truth"] is False]
    snow_truth = [r for r in rows if r["snow_truth"] is True]
    veil_up = [r for r in rows if r["own_veil_up"]]
    veil_down = [r for r in rows if not r["own_veil_up"]]
    for r in rows:
        r["guard_effect_on_top1"] = _guard_effect(r)
    effects = Counter(r["guard_effect_on_top1"] for r in rows if r["guard_effect_on_top1"])
    scored = [r for r in rows if r["snow_truth"] is not None]

    fail_tracked = _summary(rows, "as_tracked|guard_off")
    fail_no_snow = _summary(rows, "no_snow|guard_off")
    typed_ok = sum(1 for r in scored if r["typed_snow_correct"])
    drop = (
        fail_tracked["top1_failing_aurora_veil"] == 0
        and fail_no_snow["top1_failing_aurora_veil"] == 0
        and max(fail_tracked["p_failing_aurora_veil_mean"], fail_no_snow["p_failing_aurora_veil_mean"]) < 0.05
        and max(fail_tracked["p_failing_aurora_veil_max"], fail_no_snow["p_failing_aurora_veil_max"]) < 0.20
        and typed_ok == len(scored)
    )
    summary = {
        "decision": "DROP_GUARD" if drop else "KEEP_GUARD_FIX_MEGA_EXCEPTION",
        "aurora_veil_decisions": len(rows),
        "with_snow_truth": len(scored),
        "typed_tracker_snow_correct": typed_ok,
        "legacy_tracker_snow_correct": sum(1 for r in scored if r["legacy_snow_correct"]),
        "guard_blocks_as_tracked": sum(1 for r in rows if r["guard_blocks_as_tracked"]),
        "guard_as_designed_blocks_as_tracked": sum(1 for r in rows if r["guard_as_designed_blocks_as_tracked"]),
        "guard_blocks_only_because_of_mega_exception_bug": sum(
            1 for r in rows if r["guard_blocks_as_tracked"] and not r["guard_as_designed_blocks_as_tracked"]
        ),
        "guard_changes_top1_as_tracked": sum(effects.values()),
        "guard_effect_on_top1": dict(effects),
        "all_decisions": {k: _summary(rows, k) for k in (
            "snow|guard_off", "no_snow|guard_off", "no_snow|guard_on", "as_tracked|guard_off", "as_tracked|guard_on")},
        "veil_down_decisions": {k: _summary(veil_down, k) for k in ("snow|guard_off", "no_snow|guard_off")},
        "veil_up_decisions": {k: _summary(veil_up, k) for k in ("snow|guard_off", "no_snow|guard_off", "snow|guard_on")},
        "truth_no_snow_decisions": {k: _summary(no_snow_truth, k) for k in ("as_tracked|guard_off", "as_tracked|guard_on")},
        "truth_snow_decisions": {k: _summary(snow_truth, k) for k in ("as_tracked|guard_off", "as_tracked|guard_on")},
    }

    payload = {
        "schema": "switch-aurora-veil-guard-counterfactual-v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "question": "Can the temporary no-Snow Aurora Veil mask in SwitchPolicyAdvisor be removed?",
        "method": (
            "Replay cached 1 Hz observations of every Mega Froslass session through SwitchBattleStateMachine "
            "(typed field events) and, in parallel, the same machine with typed_field_events=False (legacy string "
            "tracker). At each newly issued TURN_DECISION with an Aurora Veil user active, query the checkpoint's "
            "full action distribution with Snow set / cleared in the observation and the guard on / off. "
            "Snow truth: blind decision labels where they exist, else the field ticker read that turn."
        ),
        "decision_rule": DECISION_RULE,
        "provenance": {
            "checkpoint_file_sha256": advisor.checkpoint_file_sha256,
            "model_param_sha256": advisor.model_param_sha256,
            "pikapro_version": advisor.pikapro_version,
            "team_file": str(DEFAULT_TEAM_PATH.relative_to(ROOT)).replace("\\", "/"),
            "sessions": sess_meta,
        },
        "summary": summary,
        "decisions": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"[av-cf] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
