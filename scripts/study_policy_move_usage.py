"""How a doubles checkpoint uses its moves in pikapro self-play, and how many status moves the team pools carry.

Pool composition: share of move slots that are status moves (Protect-like moves counted apart) in the human
team corpus and in the training roster. Self-play: the checkpoint plays itself on roster teams (90% real
regulation teams, 10% carryover, as the trainer samples them); for every move decision each selectable move
counts as available, and the chosen one as used, so ``use_rate = used / available`` per move and per category.
``--encore-side`` gives one side a corpus team with a Prankster Encore Whimsicott and adds Encore stats
(how often it Encores, whether Encores land on Protect users, whether the other side Protects less once
Encore is revealed).

  python scripts/study_policy_move_usage.py --checkpoint cluster_artifacts/md_tranche_v3_5m_spread_prio_seed0/final.pt --games 400
  python scripts/study_policy_move_usage.py --checkpoint ... --games 300 --encore-side
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pikapro as pk  # noqa: E402

from config.regulation import REGULATION  # noqa: E402
from scripts.qualify_md_checkpoint import load_model  # noqa: E402
from src.cv_bridge.switch_live_advisor import DEFAULT_DEX_PATH, PROTECT_STALL_MOVES  # noqa: E402
from src.doubles.selfplay.fork_search import BattleSeat  # noqa: E402
from src.doubles.selfplay.md_channel_session import champions_vgc_columns  # noqa: E402
from src.doubles.selfplay.native_slot_policy import SlotObservation  # noqa: E402
from src.doubles.selfplay.pikapro_env import FORMAT  # noqa: E402

DATA = ROOT / "data" / REGULATION.slug
PROTECT_NAMES = {"Protect", "Detect", "Spiky Shield", "King's Shield", "Baneful Bunker", "Silk Trap",
                 "Burning Bulwark", "Obstruct"}


def _mons(packed: str) -> list[list[str]]:
    """[[species, move_id, ...], ...] from a packed team."""
    out = []
    for m in packed.split("]"):
        f = m.split("|")
        if len(f) > 4:
            out.append([(f[1] or f[0])] + [re.sub(r"[^a-z0-9]", "", mv.lower()) for mv in f[4].split(",") if mv])
    return out


def move_category(move_id: str, dex_moves: dict) -> str:
    if move_id in PROTECT_STALL_MOVES:
        return "protect"
    cat = str((dex_moves.get(move_id) or {}).get("category") or "")
    return "status" if cat == "Status" else "damaging"


def pool_composition(teams: list[str], dex_moves: dict) -> dict:
    slots = Counter()
    per_move = Counter()
    status_per_team = []
    for t in teams:
        n_status = 0
        for mon in _mons(t):
            for mv in mon[1:]:
                c = move_category(mv, dex_moves)
                slots[c] += 1
                if c == "status":
                    per_move[mv] += 1
                    n_status += 1
        status_per_team.append(n_status)
    total = sum(slots.values()) or 1
    return {
        "teams": len(teams),
        "move_slots": total,
        "share": {k: round(v / total, 4) for k, v in sorted(slots.items())},
        "status_moves_per_team_mean": round(float(np.mean(status_per_team)), 2) if status_per_team else 0.0,
        "top_status_moves_per_100_teams": {
            mv: round(100 * n / max(1, len(teams)), 1) for mv, n in per_move.most_common(25)
        },
    }


def roster_teams(path: Path) -> tuple[list[str], list[str]]:
    r = json.loads(path.read_text(encoding="utf-8"))
    packed = r["packed_teams"]
    md = [packed[i] for i in (r.get("md_indices") or range(len(packed)))]
    carry = [packed[i] for i in (r.get("carryover_indices") or [])]
    return md, carry


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--roster", type=Path, default=DATA / f"{REGULATION.slug.replace('reg_', '')}_train_roster_v3.json")
    ap.add_argument("--corpus", type=Path, default=DATA / f"{REGULATION.slug.replace('reg_', '')}_competitive_teams.json")
    ap.add_argument("--games", type=int, default=400)
    ap.add_argument("--play", choices=("sample", "greedy"), default="sample")
    ap.add_argument("--encore-side", action="store_true")
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    dex_moves = json.loads(DEFAULT_DEX_PATH.read_text(encoding="utf-8"))["moves"]
    corpus = [t["packed_team"] for t in json.loads(args.corpus.read_text(encoding="utf-8"))["teams"]]
    md, carry = roster_teams(args.roster)
    result: dict = {
        "checkpoint": str(args.checkpoint),
        "roster": str(args.roster),
        "play": args.play,
        "encore_side": args.encore_side,
        "pool": {
            "corpus": pool_composition(corpus, dex_moves),
            "roster_regulation_teams": pool_composition(md, dex_moves),
            "roster_carryover_teams": pool_composition(carry, dex_moves),
        },
    }

    layout = SlotObservation.from_columns(champions_vgc_columns())
    model = load_model(args.checkpoint, layout, args.device)[0]
    rng = random.Random(args.seed)
    np_rng = np.random.default_rng(args.seed)
    enc_teams = [t for t in corpus if any(
        len(f) > 4 and (f[1] or f[0]) == "Whimsicott" and f[3] == "Prankster" and "Encore" in f[4].split(",")
        for f in (raw.split("|") for raw in t.split("]"))
    )]

    avail: Counter = Counter()
    used: Counter = Counter()
    switches = decisions = 0
    st: Counter = Counter()
    t0 = time.perf_counter()

    def pick_team() -> str:
        return rng.choice(md) if (not carry or rng.random() < 0.9) else rng.choice(carry)

    for g in range(args.games):
        enc_side = g % 2
        if args.encore_side:
            te, to = rng.choice(enc_teams), pick_team()
            pair = (te, to) if enc_side == 0 else (to, te)
        else:
            pair = (pick_team(), pick_team())
        seat = BattleSeat(pk.Battle(FORMAT, pair, seed=rng.randrange(1 << 30)), pair, ots=rng.random() < 0.5)
        guard = 0
        while not seat.battle.over and guard < 400:
            guard += 1
            choices = {}
            for side in (0, 1):
                if seat.battle.request_kind(side) in (None, "wait", ""):
                    continue
                ch = seat.channel(side)
                if not ch.needs_action:
                    continue
                with torch.inference_mode():
                    lg, _ = model(torch.as_tensor(model.layout.encode_channel(ch)[None], device=args.device),
                                  torch.as_tensor(ch.mask[None], device=args.device))
                pr = lg[0].exp().cpu().numpy()
                act = int(np.argmax(pr)) if args.play == "greedy" else int(np_rng.choice(len(pr), p=pr / pr.sum()))
                cmd = str(ch.choice(act))
                choices[side] = cmd
                req = json.loads(seat.battle.request_json(side))
                if req.get("forceSwitch") or req.get("teamPreview") or "active" not in req:
                    continue
                parts = [p.strip().split() for p in cmd.split(",")]
                for i, entry in enumerate(req["active"]):
                    if i >= len(parts) or not parts[i] or parts[i][0] == "pass":
                        continue
                    mvs = entry.get("moves") or []
                    sel = [m["id"] for m in mvs if not m.get("disabled") and m.get("id")]
                    decisions += 1
                    for mid in sel:
                        avail[mid] += 1
                    if parts[i][0] == "switch":
                        switches += 1
                    elif parts[i][0] == "move" and parts[i][1].isdigit():
                        k = int(parts[i][1]) - 1
                        if 0 <= k < len(mvs):
                            used[mvs[k]["id"]] += 1
            for side, cmd in choices.items():
                try:
                    seat.battle.submit(side, cmd)
                except ValueError:
                    pass  # hidden Disable / trapping: the updated request is answered on the next pass
        st["games"] += 1
        if args.encore_side:
            _encore_stats(seat, enc_side, st)
        if (g + 1) % 100 == 0:
            print(f"games {g + 1}: {time.perf_counter() - t0:.0f}s", flush=True)

    by_cat: dict[str, Counter] = defaultdict(Counter)
    for mid in set(avail) | set(used):
        c = move_category(mid, dex_moves)
        by_cat[c]["available"] += avail[mid]
        by_cat[c]["used"] += used[mid]
    n_used = sum(used.values()) or 1
    result["selfplay"] = {
        "games": st["games"],
        "slot_decisions": decisions,
        "switch_share": round(switches / max(1, decisions), 4),
        "by_category": {
            c: {"share_of_moves_used": round(v["used"] / n_used, 4),
                "use_rate_when_available": round(v["used"] / max(1, v["available"]), 4),
                "available": v["available"], "used": v["used"]}
            for c, v in sorted(by_cat.items())
        },
        "status_moves": sorted(
            ({"move": mid, "available": avail[mid], "used": used[mid],
              "use_rate": round(used[mid] / max(1, avail[mid]), 4)}
             for mid in avail if move_category(mid, dex_moves) == "status" and avail[mid] >= 50),
            key=lambda r: -r["available"],
        )[:40],
    }
    if args.encore_side:
        def r(a: str, b: str) -> float:
            return round(st[a] / max(1, st[b]), 4)
        result["encore"] = {
            "counts": {k: v for k, v in st.items() if k != "games"},
            "whim_encore_rate_after_opp_protect": r("whim_encore_after_opp_protect", "whim_turns_after_opp_protect"),
            "whim_encore_rate_other_turns": r("whim_encore_other_turns", "whim_turns_other_turns"),
            "opp_protect_rate_no_whim": r("opp_protect_no_whim", "opp_moves_no_whim"),
            "opp_protect_rate_whim_unrevealed": r("opp_protect_whim_unrevealed", "opp_moves_whim_unrevealed"),
            "opp_protect_rate_whim_encore_revealed": r("opp_protect_whim_revealed", "opp_moves_whim_revealed"),
            "encore_side_win_rate": r("enc_side_wins", "games"),
        }
    print(json.dumps({k: v for k, v in result.items() if k != "pool"} | {"pool_share": {
        k: v["share"] for k, v in result["pool"].items()}}, indent=1))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


def _encore_stats(seat: BattleSeat, enc_side: int, st: Counter) -> None:
    """Encore use by the Whimsicott side and Protect use by the other side, from the public log."""
    es, os_ = f"p{enc_side + 1}", f"p{2 - enc_side}"
    st["enc_side_wins"] += seat.battle.winner == enc_side
    turn = 0
    whim_slot = None
    revealed = False
    moved: dict[int, dict[str, str]] = defaultdict(dict)
    for ln in seat.battle.log(None, 0):
        parts = ln.split("|")
        if len(parts) < 3:
            continue
        tag = parts[1]
        if tag == "turn":
            turn = int(parts[2])
        elif tag in ("switch", "drag") and parts[2].startswith(es):
            if "Whimsicott" in parts[3]:
                whim_slot = parts[2][:3]
            elif whim_slot == parts[2][:3]:
                whim_slot = None
        elif tag == "faint" and whim_slot and parts[2].startswith(whim_slot) and "Whimsicott" in parts[2]:
            whim_slot = None
        elif tag == "move" and len(parts) > 3:
            who, mv = parts[2], parts[3]
            moved[turn][who] = mv
            if who.startswith(es) and "Whimsicott" in who:
                st["whim_moves"] += 1
                if mv == "Encore":
                    st["whim_encores"] += 1
                    revealed = True
            if who.startswith(os_):
                ctx = "whim_revealed" if (whim_slot and revealed) else "whim_unrevealed" if whim_slot else "no_whim"
                st["opp_moves_" + ctx] += 1
                st["opp_protect_" + ctx] += mv in PROTECT_NAMES
        elif tag == "-start" and len(parts) > 3 and parts[3].endswith("Encore") and parts[2].startswith(os_):
            st["encores_landed"] += 1
            name = parts[2].split(": ", 1)[-1]
            prev = next((mv for tt in (turn, turn - 1) for who, mv in moved.get(tt, {}).items()
                         if who.startswith(os_) and who.split(": ", 1)[-1] == name), None)
            st["encores_on_protect" if prev in PROTECT_NAMES else "encores_on_other"] += 1
    for tt, mv_map in moved.items():
        whim_mv = next((m for w, m in mv_map.items() if w.startswith(es) and "Whimsicott" in w), None)
        if whim_mv is None:
            continue
        prot_prev = any(w.startswith(os_) and m in PROTECT_NAMES for w, m in moved.get(tt - 1, {}).items())
        k = "after_opp_protect" if prot_prev else "other_turns"
        st[f"whim_turns_{k}"] += 1
        st[f"whim_encore_{k}"] += whim_mv == "Encore"


if __name__ == "__main__":
    raise SystemExit(main())
