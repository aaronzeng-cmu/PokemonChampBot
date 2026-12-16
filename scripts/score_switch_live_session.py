"""Score live Switch advisor publications against blind video labels (Step 5).

Reads a labels fixture such as ``tests/fixtures/switch_advisor/labeled_live_dec13_15.json``
(decision windows labeled from OBS recordings before the journal was read) and each
session's ``events.jsonl``. Every published recommendation is placed on the recording's
timeline using the clip start time in its file name, then matched to the labeled
decision window it falls in.

Per decision it reports coverage (advice published before the menu closed), time to
first advice from the first labeled menu frame, the move timer left at that moment,
re-issued or revised commands, and content errors: wrong acting species or slot,
fabricated pass, a switch to a Pokemon that cannot enter, a target that is not on the
field, a preview from the wrong team, and cross-battle carryover. Publications outside
any labeled window are listed as unmatched.

    python scripts/score_switch_live_session.py \
        --labels tests/fixtures/switch_advisor/labeled_live_dec13_15.json \
        --out docs/evidence/switch-live-step5-dec13-15.json
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MOVE_TIMER_S = 45.0
PREVIEW_TIMER_S = 90.0
PRE_WINDOW_S = 3.0  # advice may precede the first 2 Hz MOVE TIME sample
LATE_GRACE_S = 0.5  # the menu closes within one sample after the last labeled frame
POST_WINDOW_S = 6.0  # publications this late are still attributed, but as late


def norm(name: str | None) -> str:
    return re.sub(r"[^a-z0-9]", "", (name or "").lower())


def same_species(published: str | None, labeled: str | None) -> bool:
    a, b = norm(published), norm(labeled)
    if not a or not b:
        return False
    return a.startswith(b) or b.startswith(a)


def clip_start_utc(clip: str, utc_offset_hours: float) -> datetime:
    local = datetime.strptime(clip, "%Y-%m-%d %H-%M-%S")
    return (local - timedelta(hours=utc_offset_hours)).replace(tzinfo=timezone.utc)


def load_events(path: Path) -> list[dict[str, Any]]:
    events = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            event = json.loads(line)
            event["_utc"] = datetime.fromisoformat(event["utc"])
            events.append(event)
    return events


def slot_state(entry: list | None) -> dict[str, Any]:
    if not entry or entry[0] == "vacant":
        return {"vacant": True, "species": None}
    return {"vacant": False, "species": entry[0], "hp": entry[1] if len(entry) > 1 else None}


def advice_status_timeline(events: list[dict[str, Any]]) -> list[tuple[datetime, str, dict | None]]:
    """(time, status, recommendation or None) for every event that sets what the HUD shows."""
    out: list[tuple[datetime, str, dict | None]] = []
    for e in events:
        kind = e["kind"]
        if kind == "recommendation":
            out.append((e["_utc"], "ready", e))
        elif kind == "advice_status":
            # Journals from Dec 16 on record every status change; "ready" here repeats the live recommendation.
            if e.get("advice_status") != "ready":
                out.append((e["_utc"], e["advice_status"], None))
        elif kind == "advice_expired":
            out.append((e["_utc"], "expired", None))
        elif kind == "advice_pending":
            out.append((e["_utc"], "pending", None))
        elif kind == "state_change" and e.get("advice_status") and e["advice_status"] != "ready":
            out.append((e["_utc"], e["advice_status"], None))
    # carry the live recommendation forward through "ready" state changes
    return out


def parse_part(part: str) -> dict[str, Any]:
    part = part.strip()
    m = re.match(r"^Slot (\d): Pass$", part)
    if m:
        return {"pass": True, "species": None}
    m = re.match(r"^Switch in: (.+)$", part)
    if m:
        return {"switch_in": m.group(1).strip()}
    if ":" not in part:
        return {"raw": part}
    species, action = part.split(":", 1)
    action = action.strip()
    out: dict[str, Any] = {"species": species.strip(), "action": action}
    m = re.match(r"^Switch → (.+)$", action)
    if m:
        out["switch_to"] = m.group(1).strip()
    elif action == "Pass":
        out["pass"] = True
    else:
        m = re.match(r"^(.*?) → (.+)$", action)
        if m:
            out["move"] = m.group(1).replace("[MEGA]", "").strip()
            out["target"] = m.group(2).strip()
        else:
            out["move"] = action.replace("[MEGA]", "").strip()
    return out


def check_content(rec: dict, dec: dict, clip: dict, fmt: str) -> list[str]:
    """Return content errors for one publication against its labeled decision."""
    r = rec["recommendation"]
    human = r.get("top_human") or ""
    command = r.get("top_command") or ""
    phase = dec["phase"]
    errors: list[str] = []
    own_team = [norm(s) for s in clip.get("own_team", [])]
    brought = [norm(s) for s in clip.get("own_brought", [])]

    if phase == "TEAM_PREVIEW":
        names = re.split(r"[|+,:]", human.replace("Leads", "").replace("Lead", "").replace("Back", ""))
        names = [n.strip() for n in names if n.strip()]
        for n in names:
            if not any(same_species(n, t) for t in own_team):
                errors.append(f"preview_off_team:{n}")
        return errors

    parts = [parse_part(p) for p in human.split("  |  ")]
    if fmt == "singles":
        own = slot_state(dec.get("own"))
        p = parts[0] if parts else {}
        if phase == "FORCE_SWITCH":
            target = p.get("switch_in")
            if not target or not any(same_species(target, s) for s in dec.get("legal_switch", [])):
                errors.append(f"illegal_replacement:{target}")
            return errors
        if not same_species(p.get("species"), own["species"]):
            errors.append(f"wrong_active:{p.get('species')}!={own['species']}")
        if p.get("switch_to"):
            to = p["switch_to"]
            if same_species(to, own["species"]) or not any(same_species(to, b) for b in brought):
                errors.append(f"illegal_switch:{to}")
        return errors

    # doubles
    slots = [slot_state(dec.get("ally_a")), slot_state(dec.get("ally_b"))]
    opps = [slot_state(dec.get("opp_a")), slot_state(dec.get("opp_b"))]
    cmd_parts = [c.strip() for c in command.split(",")]
    if phase == "FORCE_SWITCH":
        acting = set(dec.get("acting", []))
        chosen = []
        for i, c in enumerate(cmd_parts[:2]):
            slot_name = ("ally_a", "ally_b")[i]
            if c == "pass":
                if slot_name in acting:
                    errors.append(f"fabricated_pass:{slot_name}")
            elif c.startswith("switch"):
                if slot_name not in acting:
                    errors.append(f"wrong_slot_replacement:{slot_name}")
        for p in parts:
            if "switch_in" in p:
                chosen.append(p["switch_in"])
                if not any(same_species(p["switch_in"], s) for s in dec.get("legal_switch", [])):
                    errors.append(f"illegal_replacement:{p['switch_in']}")
        if len(chosen) != len(set(norm(c) for c in chosen)):
            errors.append("duplicate_replacement")
        return errors

    actives = [s["species"] for s in slots if not s["vacant"]]
    opp_actives = [s["species"] for s in opps if not s["vacant"]]
    opp_seen = [norm(s) for s in clip.get("opp_seen", [])]
    for i, slot in enumerate(slots):
        slot_name = ("ally_a", "ally_b")[i]
        p = parts[i] if i < len(parts) else {}
        if slot["vacant"]:
            if not p.get("pass"):
                errors.append(f"action_for_vacant:{slot_name}")
            continue
        if p.get("pass"):
            errors.append(f"fabricated_pass:{slot_name}")
            continue
        if not same_species(p.get("species"), slot["species"]):
            errors.append(f"wrong_slot:{slot_name}:{p.get('species')}!={slot['species']}")
        if p.get("switch_to"):
            to = p["switch_to"]
            if any(same_species(to, a) for a in actives) or not any(same_species(to, b) for b in brought):
                errors.append(f"illegal_switch:{slot_name}:{to}")
        target = p.get("target")
        if target and not any(same_species(target, a) for a in actives):
            if not any(same_species(target, o) for o in opp_actives):
                kind = "target_not_active" if any(same_species(target, o) for o in opp_seen) else "target_unknown"
                errors.append(f"{kind}:{slot_name}:{target}")
    return errors


def score(labels_path: Path) -> dict[str, Any]:
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    offset = float(labels.get("utc_offset_hours", -5))
    decisions_out: list[dict[str, Any]] = []
    unmatched: list[dict[str, Any]] = []
    sessions_out = []
    for sess in labels["sessions"]:
        events = load_events(ROOT / sess["live_log_dir"] / "events.jsonl")
        recs = [e for e in events if e["kind"] == "recommendation"]
        refreshes = [e for e in events if e["kind"] == "evidence_refresh"]
        advice_events = advice_status_timeline(events)
        # Older journals logged status only on screen changes, so expiry inside a run of unclassified
        # frames is missing and stale_at_open is an upper bound there.
        exact_status = any(e["kind"] == "advice_status" for e in events)
        clips = sess["clips"]
        starts = [clip_start_utc(c["clip"], offset) for c in clips]
        spans = []
        for i, c in enumerate(clips):
            end = starts[i + 1] if i + 1 < len(clips) else starts[i] + timedelta(seconds=c.get("result_s", 600) + 60)
            spans.append((starts[i], end))
        assigned: dict[int, list[dict]] = {}
        for rec in recs:
            ci = next((i for i, (a, b) in enumerate(spans) if a - timedelta(seconds=15) <= rec["_utc"] < b), None)
            if ci is None:
                unmatched.append({"session": sess["session_id"], "utc": rec["utc"], "reason": "outside_clips"})
                continue
            clip = clips[ci]
            t = (rec["_utc"] - starts[ci]).total_seconds()
            phase = rec.get("choice_reason")
            best = None
            for di, d in enumerate(clip["decisions"]):
                lo = d["start"] - (PRE_WINDOW_S if d["phase"] != "TEAM_PREVIEW" else 15.0)
                hi = d["end"] + POST_WINDOW_S
                if lo <= t <= hi and d["phase"] == phase:
                    gap = abs(t - d["start"]) if t < d["start"] else 0.0
                    key = (gap, d["start"])
                    if best is None or key < best[0]:
                        best = (key, di)
            if best is None:
                unmatched.append({"session": sess["session_id"], "clip": clip["clip"], "t": round(t, 2),
                                  "battle": rec["battle"], "turn": rec["turn"], "phase": phase,
                                  "command": rec["recommendation"].get("top_command"),
                                  "human": rec["recommendation"].get("top_human")})
                continue
            assigned.setdefault(id(clip["decisions"][best[1]]), []).append(rec)

        for ci, clip in enumerate(clips):
            fmt = clip["format"]
            battles = {r["battle"] for d in clip["decisions"] for r in assigned.get(id(d), [])}
            for d in clip["decisions"]:
                rs = sorted(assigned.get(id(d), []), key=lambda e: e["_utc"])
                s_utc = starts[ci] + timedelta(seconds=d["start"])
                e_utc = starts[ci] + timedelta(seconds=d["end"])
                row: dict[str, Any] = {
                    "id": d["id"], "session": sess["session_id"], "clip": clip["clip"], "format": fmt,
                    "phase": d["phase"], "reason": d.get("reason"), "turn": d.get("turn"),
                    "start_s": d["start"], "end_s": d["end"], "publications": len(rs),
                }
                usable = [r for r in rs if r["_utc"] <= e_utc + timedelta(seconds=LATE_GRACE_S)]
                row["covered"] = bool(usable)
                if rs:
                    first = rs[0]
                    lat = (first["_utc"] - s_utc).total_seconds()
                    row["first_advice_s"] = round(d["start"] + lat, 2)
                    row["latency_s"] = round(lat, 2)
                    timer = PREVIEW_TIMER_S if d["phase"] == "TEAM_PREVIEW" else MOVE_TIMER_S
                    row["timer_left_s"] = round(timer - max(0.0, lat), 1) if d["phase"] != "TEAM_PREVIEW" else None
                    row["late"] = not usable
                    cmds = [r["recommendation"].get("top_command") for r in rs]
                    row["commands"] = [r["recommendation"].get("top_human") for r in rs]
                    row["reissued_same_command"] = sum(1 for i in range(1, len(cmds)) if cmds[i] == cmds[i - 1])
                    row["revised_command"] = sum(1 for i in range(1, len(cmds)) if cmds[i] != cmds[i - 1])
                    row["advisor_turns"] = sorted({r["turn"] for r in rs})
                    errs: list[str] = []
                    for r in rs:
                        errs.extend(check_content(r, d, clip, fmt))
                    row["content_errors"] = sorted(set(errs))
                    row["battle_index"] = sorted({r["battle"] for r in rs})
                    row["top_prob"] = round(rs[-1]["recommendation"]["candidates"][0].get("prob", 0.0), 3)
                else:
                    row.update({"late": False, "content_errors": [], "commands": []})
                # advice from an earlier decision still shown as ready when this menu opened
                prior = [a for a in advice_events if a[0] <= s_utc]
                stale = bool(prior) and prior[-1][1] == "ready" and prior[-1][2] is not None and prior[-1][2] not in rs
                row["stale_at_open"] = stale
                row["status_journal"] = "exact" if exact_status else "screen_changes_only"
                if stale:
                    nxt = [a for a in advice_events if a[0] > s_utc]
                    row["stale_cleared_after_s"] = round((nxt[0][0] - s_utc).total_seconds(), 2) if nxt else None
                # how long this decision's advice stayed ready after its menu closed
                if rs:
                    after = [a for a in advice_events if a[0] > e_utc + timedelta(seconds=LATE_GRACE_S)]
                    status_then = [a for a in advice_events if a[0] <= e_utc + timedelta(seconds=LATE_GRACE_S)]
                    if status_then and status_then[-1][1] == "ready":
                        cleared = next((a[0] for a in after if a[1] != "ready" or a[2] is not None), None)
                        row["ready_after_close_s"] = round((cleared - e_utc).total_seconds(), 2) if cleared else None
                    else:
                        row["ready_after_close_s"] = 0.0
                row["refreshes"] = sum(1 for e in refreshes if s_utc - timedelta(seconds=PRE_WINDOW_S) <= e["_utc"] <= e_utc + timedelta(seconds=LATE_GRACE_S))
                decisions_out.append(row)
            sessions_out.append({"session": sess["session_id"], "clip": clip["clip"], "format": fmt,
                                 "outcome": clip.get("battle_outcome"), "battle_indices": sorted(battles),
                                 "cross_battle": len(battles) > 1})
    return {"decisions": decisions_out, "unmatched": unmatched, "clips": sessions_out}


def pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    k = min(len(values) - 1, max(0, int(round(q * (len(values) - 1)))))
    return round(values[k], 2)


def summarize(result: dict[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for fmt in ("singles", "doubles"):
        rows = [r for r in result["decisions"] if r["format"] == fmt]
        if not rows:
            continue
        by_phase = {}
        for phase in ("TEAM_PREVIEW", "TURN_DECISION", "FORCE_SWITCH"):
            pr = [r for r in rows if r["phase"] == phase]
            lats = [r["latency_s"] for r in pr if "latency_s" in r]
            timers = [r["timer_left_s"] for r in pr if r.get("timer_left_s") is not None]
            linger = [r["ready_after_close_s"] for r in pr if r.get("ready_after_close_s") is not None]
            by_phase[phase] = {
                "labeled": len(pr), "covered": sum(r["covered"] for r in pr),
                "latency_p50_s": pct(lats, 0.5), "latency_p95_s": pct(lats, 0.95), "latency_max_s": max(lats) if lats else None,
                "timer_left_min_s": min(timers) if timers else None,
                "stale_at_open": sum(r["stale_at_open"] for r in pr),
                "ready_after_close_p50_s": pct(linger, 0.5), "ready_after_close_max_s": max(linger) if linger else None,
            }
        summary[fmt] = {
            "labeled": len(rows), "covered": sum(r["covered"] for r in rows),
            "late": sum(r.get("late", False) for r in rows),
            "reissued_same_command": sum(r.get("reissued_same_command", 0) for r in rows),
            "revised_command": sum(r.get("revised_command", 0) for r in rows),
            "content_errors": sum(1 for r in rows if r["content_errors"]),
            "stale_at_open": sum(r["stale_at_open"] for r in rows),
            "stale_measure": ("exact" if all(r["status_journal"] == "exact" for r in rows)
                              else "upper_bound_from_screen_changes"),
            "by_phase": by_phase,
        }
    summary["unmatched_publications"] = len(result["unmatched"])
    summary["cross_battle_clips"] = sum(c["cross_battle"] for c in result["clips"])
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    result = score(args.labels)
    result["summary"] = summarize(result)
    text = json.dumps(result, indent=1, ensure_ascii=False, default=str)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(json.dumps(result["summary"], indent=1))
    for r in result["decisions"]:
        flags = []
        if not r["covered"]:
            flags.append("UNCOVERED" if not r["publications"] else "LATE")
        if r.get("reissued_same_command"):
            flags.append(f"reissue x{r['reissued_same_command']}")
        if r.get("revised_command"):
            flags.append(f"revised x{r['revised_command']}")
        if r["content_errors"]:
            flags.append("errors " + ",".join(r["content_errors"]))
        if r["stale_at_open"]:
            flags.append(f"stale {r.get('stale_cleared_after_s')}s")
        if flags:
            print(f"{r['id']:10s} {r['phase']:13s} t={r['start_s']:6.1f}-{r['end_s']:6.1f} lat={r.get('latency_s')} :: {'; '.join(flags)}")
    for u in result["unmatched"]:
        print("UNMATCHED", u)


if __name__ == "__main__":
    main()
