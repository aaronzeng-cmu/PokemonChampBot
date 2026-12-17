"""Pool-wide Regulation M-D best-team discovery by bot win rate (native pikapro==0.3.0 VecEnv).

Evaluates a pool of legal Regulation M-D teams piloted symmetrically on both sides by a frozen
NativeSlotPolicyV2 checkpoint so policy strength cancels out and team strength is isolated:

  Stage 1 (Broad Pool Screening):
    Deduplicates by 6-species family (keeping the highest spread-fidelity representative per family)
    and plays mirrored matchups across CTS and/or OTS modes, computing exact Wilson 95% CIs and
    opponent-adjusted Bradley-Terry Elo ratings.

  Stage 2 (Top-K Full Round-Robin Confirmation):
    Takes the Stage 1 Top-K finalists (plus ``--include-own-team`` if provided) and runs a full
    mirrored round-robin across all pairs so the leading teams have tight confidence intervals and
    exact pairwise head-to-head records.

Runs locally on CPU/GPU or on MIT Engaging GPU nodes (packaged in the v3 bundle).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION  # noqa: E402
from src.doubles.selfplay.common import parameter_hash, require  # noqa: E402
from src.doubles.selfplay.native_slot_policy import SlotObservation  # noqa: E402
from src.doubles.selfplay.native_slot_policy_v2 import NativeSlotPolicyV2  # noqa: E402
from src.doubles.selfplay.pikapro_env import FORMAT, load_pikapro  # noqa: E402
from src.doubles.selfplay.provenance import file_hash, write_json  # noqa: E402


def _to_id(s: str) -> str:
    return "".join(ch for ch in str(s).lower() if ch.isalnum())


def _packed_species(packed: str) -> list[str]:
    out = []
    for raw in packed.split("]"):
        parts = raw.split("|")
        if len(parts) >= 2:
            out.append(parts[1] or parts[0])
    return out


def _family_hash(packed: str) -> str:
    sp = sorted(_to_id(s) for s in _packed_species(packed))
    return hashlib.sha256("|".join(sp).encode("utf-8")).hexdigest()


def _spread_tier(ev_source: str, exact_ev_mons: int) -> str:
    if ev_source == "exact_pokepaste" or exact_ev_mons >= 6:
        return "exact_6of6"
    if exact_ev_mons >= 4:
        return "published_majority"
    if exact_ev_mons >= 1:
        return "published_partial"
    return "inferred_ots"


def _spread_rank(ev_source: str, exact_ev_mons: int) -> tuple[int, int]:
    tier = _spread_tier(ev_source, exact_ev_mons)
    score = {"exact_6of6": 3, "published_majority": 2, "published_partial": 1, "inferred_ots": 0}[tier]
    return (score, int(exact_ev_mons))


def wilson_ci95(wins: float, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total <= 0:
        return (0.0, 1.0)
    p = wins / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)
    return (max(0.0, center - half), min(1.0, center + half))


def fit_bradley_terry_elo(n_teams: int, pairwise_wins: dict[tuple[int, int], float],
                          pairwise_games: dict[tuple[int, int], int],
                          *, prior: float = 0.5, iters: int = 80) -> np.ndarray:
    """MM algorithm for regularized Bradley-Terry ratings anchored at 1500 Elo."""
    strength = np.ones(n_teams, dtype=np.float64)
    wins_i = np.full(n_teams, prior, dtype=np.float64)
    opps: list[list[tuple[int, int]]] = [[] for _ in range(n_teams)]
    for (i, j), g in pairwise_games.items():
        if i == j or g <= 0:
            continue
        w = pairwise_wins.get((i, j), 0.0)
        wins_i[i] += w
        opps[i].append((j, g))
    for _ in range(iters):
        new_s = np.empty_like(strength)
        for i in range(n_teams):
            denom = prior * 2.0 / (strength[i] + 1.0)
            for j, g in opps[i]:
                denom += g / (strength[i] + strength[j])
            new_s[i] = wins_i[i] / max(denom, 1e-12)
        new_s /= math.exp(float(np.mean(np.log(np.maximum(new_s, 1e-12)))))
        if float(np.max(np.abs(new_s - strength))) < 1e-7:
            strength = new_s
            break
        strength = new_s
    elo = 1500.0 + 400.0 * np.log10(np.maximum(strength, 1e-12))
    elo -= float(np.mean(elo)) - 1500.0
    return elo


def _load_own_team_entry(path: Path, pk) -> dict[str, Any]:
    raw_text = path.read_text(encoding="utf-8").strip()
    errs = pk.validate(raw_text, FORMAT)
    require(not errs, f"Own team {path} failed pikapro validation: {errs}")
    packed = pk.pack(raw_text, FORMAT) if hasattr(pk, "pack") else raw_text
    species = _packed_species(packed) if "]" in packed else []
    if not species:
        # Fallback parse of first header lines from Showdown paste
        for blk in raw_text.split("\n\n"):
            first = blk.strip().splitlines()[0] if blk.strip() else ""
            if first:
                sp = first.split("@")[0].strip()
                if "(" in sp and ")" in sp:
                    sp = sp.split("(")[-1].split(")")[0].strip()
                species.append(sp)
    fam = hashlib.sha256("|".join(sorted(_to_id(s) for s in species)).encode("utf-8")).hexdigest()
    return {
        "team_id": f"own_{path.stem}",
        "family_id": fam,
        "source": "own_team",
        "ev_source": "exact_pokepaste",
        "exact_ev_mons": 6,
        "spread_tier": "exact_6of6",
        "pokepaste_url": "",
        "tournament": str(path.as_posix()),
        "species": species,
        "packed_team": packed,
        "is_own_team": True,
    }


def load_pool_entries(pool_path: Path, pk, *, spread_filter: str = "published",
                      dedupe_by_family: bool = True,
                      include_own_team: Path | None = None,
                      max_teams: int | None = None) -> list[dict[str, Any]]:
    raw = json.loads(pool_path.read_text(encoding="utf-8"))
    candidates: list[dict[str, Any]] = []

    if isinstance(raw, dict) and "teams" in raw and isinstance(raw["teams"], list):
        for idx, t in enumerate(raw["teams"]):
            packed = t.get("packed_team")
            if not packed:
                continue
            ev_source = str(t.get("ev_source", ""))
            ev_mons = 6 if ev_source == "exact_pokepaste" else int(t.get("exact_ev_mons", 0))
            tier = str(t.get("spread_tier") or _spread_tier(ev_source, ev_mons))
            candidates.append({
                "team_id": str(t.get("team_id") or f"team_{idx:04d}"),
                "family_id": str(t.get("family_id") or _family_hash(packed)),
                "source": str(t.get("source", "")),
                "ev_source": ev_source,
                "exact_ev_mons": ev_mons,
                "spread_tier": tier,
                "pokepaste_url": str(t.get("pokepaste_url", "")),
                "tournament": str(t.get("tournament", "")),
                "species": list(t.get("species") or _packed_species(packed)),
                "packed_team": packed,
                "is_own_team": False,
            })
    elif isinstance(raw, dict) and "packed_teams" in raw:
        packed_list = raw["packed_teams"]
        meta_list = raw.get("team_metadata") or []
        md_set = set(raw.get("md_indices") or range(len(packed_list)))
        for idx in sorted(md_set):
            packed = packed_list[idx]
            m = meta_list[idx] if idx < len(meta_list) else {}
            ev_source = str(m.get("ev_source", ""))
            ev_mons = int(m.get("exact_ev_mons", 0))
            tier = str(m.get("spread_tier") or _spread_tier(ev_source, ev_mons))
            candidates.append({
                "team_id": str(m.get("team_id") or f"roster_{idx:04d}"),
                "family_id": str(m.get("family_id") or _family_hash(packed)),
                "source": str(m.get("source", "roster")),
                "ev_source": ev_source,
                "exact_ev_mons": ev_mons,
                "spread_tier": tier,
                "pokepaste_url": str(m.get("pokepaste_url", "")),
                "tournament": "",
                "species": _packed_species(packed),
                "packed_team": packed,
                "is_own_team": False,
            })
    else:
        raise ValueError(f"Unrecognized team pool schema in {pool_path}")

    allowed_tiers = {
        "exact": {"exact_6of6"},
        "published": {"exact_6of6", "published_majority"},
        "published_any": {"exact_6of6", "published_majority", "published_partial"},
        "all": {"exact_6of6", "published_majority", "published_partial", "inferred_ots", "carryover"},
    }[spread_filter]

    filtered: list[dict[str, Any]] = []
    for c in candidates:
        if c["spread_tier"] not in allowed_tiers:
            continue
        if pk.validate(c["packed_team"], FORMAT):
            continue
        filtered.append(c)

    if dedupe_by_family:
        by_fam: dict[str, dict[str, Any]] = {}
        for c in filtered:
            fam = c["family_id"]
            prev = by_fam.get(fam)
            if prev is None or _spread_rank(c["ev_source"], c["exact_ev_mons"]) > _spread_rank(
                prev["ev_source"], prev["exact_ev_mons"]
            ):
                by_fam[fam] = c
        filtered = sorted(
            by_fam.values(),
            key=lambda x: (_spread_rank(x["ev_source"], x["exact_ev_mons"]), x["team_id"]),
            reverse=True,
        )

    if max_teams is not None and max_teams > 0 and len(filtered) > max_teams:
        filtered = filtered[:max_teams]

    if include_own_team is not None:
        own = _load_own_team_entry(include_own_team, pk)
        if not any(e["team_id"] == own["team_id"] for e in filtered):
            filtered.append(own)

    require(len(filtered) >= 2, f"Need >=2 legal teams after filtering ({spread_filter}), got {len(filtered)}")
    return filtered


def run_matchup_batch(
    model: NativeSlotPolicyV2,
    layout: SlotObservation,
    entries: list[dict[str, Any]],
    matchups: list[tuple[int, int, str, int]],
    *,
    device: str,
    threads: int,
    batch_games: int,
    temperature: float = 0.0,
) -> list[tuple[int, int, str, int, int]]:
    """Run (i, j, mode, seed) matchups in native VecEnv chunks; return (i, j, mode, r0, r1)."""
    from pikapro.rl import VecEnv

    results: list[tuple[int, int, str, int, int]] = []
    by_mode: dict[str, list[tuple[int, int, str, int]]] = {}
    for m in matchups:
        by_mode.setdefault(m[2], []).append(m)

    for mode, items in by_mode.items():
        ots = (mode == "ots")
        for start in range(0, len(items), batch_games):
            chunk = items[start : start + batch_games]
            pairs = [(entries[i]["packed_team"], entries[j]["packed_team"]) for i, j, _, _ in chunk]
            base_seed = chunk[0][3]
            env = VecEnv(
                FORMAT,
                n=len(pairs),
                teams=pairs,
                ots=ots,
                threads=threads,
                masks="joint",
                opponent="external",
                reward="terminal",
                hp="percent",
                max_turns=200,
                spin_us=0,
                record=bool(layout.status_version),
            )
            from scripts.selfplay_slot_v2_train import _SlotVector
            env = _SlotVector(env, layout)
            step = env.reset(seed=base_seed)
            active = np.ones(len(pairs), dtype=bool)
            rewards = np.zeros((len(pairs), 2), dtype=np.int8)
            turns = 0
            while active.any():
                turns += 1
                require(turns < 512, "Native pool eval game exceeded 512 steps")
                lanes, sides = np.nonzero(step.needs_action & active[:, None])
                obs = step.obs[lanes, sides]
                mask = step.masks[lanes, sides]
                wire = np.full((len(pairs), 2), -1, dtype=np.int64)
                with torch.inference_mode():
                    lp, _ = model(torch.as_tensor(obs, device=device), torch.as_tensor(mask, device=device))
                    if temperature > 0.0:
                        probs = torch.softmax(lp / temperature, dim=1)
                        acts = torch.multinomial(probs, 1).flatten().cpu().numpy()
                    else:
                        acts = lp.argmax(dim=1).cpu().numpy()
                wire[lanes, sides] = acts
                step = env.step(wire)
                require(not step.truncated[active].any() and not env.take_errors(), "Pool eval game truncated/failed")
                ended = np.flatnonzero(active & step.terminated)
                if len(ended):
                    rewards[ended] = step.reward[ended]
                    active[ended] = False
            del env
            for k, (i, j, md, _) in enumerate(chunk):
                results.append((i, j, md, int(rewards[k, 0]), int(rewards[k, 1])))
    return results


def summarize_results(
    entries: list[dict[str, Any]],
    results: list[tuple[int, int, str, int, int]],
    subset_indices: list[int] | None = None,
) -> list[dict[str, Any]]:
    idx_list = list(range(len(entries))) if subset_indices is None else list(subset_indices)
    local_map = {orig: loc for loc, orig in enumerate(idx_list)}
    n = len(idx_list)

    wins = np.zeros(n, dtype=np.float64)
    games = np.zeros(n, dtype=np.int64)
    mode_wins = {"cts": np.zeros(n, dtype=np.float64), "ots": np.zeros(n, dtype=np.float64)}
    mode_games = {"cts": np.zeros(n, dtype=np.int64), "ots": np.zeros(n, dtype=np.int64)}
    pw_wins: dict[tuple[int, int], float] = {}
    pw_games: dict[tuple[int, int], int] = {}

    for i, j, mode, r0, r1 in results:
        if i not in local_map or j not in local_map:
            continue
        li, lj = local_map[i], local_map[j]
        s0 = 0.5 * (r0 + 1.0)
        s1 = 0.5 * (r1 + 1.0)
        wins[li] += s0
        games[li] += 1
        wins[lj] += s1
        games[lj] += 1
        if mode in mode_wins:
            mode_wins[mode][li] += s0
            mode_games[mode][li] += 1
            mode_wins[mode][lj] += s1
            mode_games[mode][lj] += 1
        pw_wins[(li, lj)] = pw_wins.get((li, lj), 0.0) + s0
        pw_games[(li, lj)] = pw_games.get((li, lj), 0) + 1
        pw_wins[(lj, li)] = pw_wins.get((lj, li), 0.0) + s1
        pw_games[(lj, li)] = pw_games.get((lj, li), 0) + 1

    bt_elo = fit_bradley_terry_elo(n, pw_wins, pw_games)
    rows: list[dict[str, Any]] = []
    for loc, orig in enumerate(idx_list):
        e = entries[orig]
        g = int(games[loc])
        w = float(wins[loc])
        wr = (w / g) if g > 0 else 0.0
        lo, hi = wilson_ci95(w, g)
        cts_g = int(mode_games["cts"][loc])
        ots_g = int(mode_games["ots"][loc])
        rows.append({
            "pool_index": orig,
            "team_id": e["team_id"],
            "family_id": e["family_id"],
            "is_own_team": bool(e.get("is_own_team", False)),
            "source": e["source"],
            "ev_source": e["ev_source"],
            "exact_ev_mons": int(e["exact_ev_mons"]),
            "spread_tier": e["spread_tier"],
            "pokepaste_url": e.get("pokepaste_url", ""),
            "species": e["species"],
            "games": g,
            "wins": round(w, 2),
            "win_rate": round(wr, 4),
            "ci95_low": round(lo, 4),
            "ci95_high": round(hi, 4),
            "bt_elo": round(float(bt_elo[loc]), 1),
            "cts_win_rate": round(float(mode_wins["cts"][loc] / cts_g), 4) if cts_g else None,
            "ots_win_rate": round(float(mode_wins["ots"][loc] / ots_g), 4) if ots_g else None,
        })
    rows.sort(key=lambda r: (r["bt_elo"], r["win_rate"], r["exact_ev_mons"]), reverse=True)
    for rank, r in enumerate(rows, start=1):
        r["rank"] = rank
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / "cluster_artifacts/md_tranche_v3_5m_spread_prio_seed0/final.pt",
        help="Frozen NativeSlotPolicyV2 checkpoint used to pilot both sides.",
    )
    ap.add_argument(
        "--pool",
        type=Path,
        default=ROOT / "data" / REGULATION.slug / "md_competitive_teams.json",
        help="Competitive teams manifest, roster, or panel JSON.",
    )
    ap.add_argument(
        "--spread-filter",
        choices=("exact", "published", "published_any", "all"),
        default="published",
        help="Spread fidelity filter (default: 'published' = 4-6/6 published EVs).",
    )
    ap.add_argument("--no-dedupe-family", action="store_true", help="Keep multiple variants per 6-species family.")
    ap.add_argument(
        "--include-own-team",
        type=Path,
        default=ROOT / "teams" / REGULATION.team_filename,
        help="Optional own team paste to benchmark alongside the pool (pass '' to skip).",
    )
    ap.add_argument("--max-teams", type=int, default=0, help="Optional cap on Stage 1 pool size (0 = all).")
    ap.add_argument("--stage1-opponents", type=int, default=8,
                    help="Distinct opponents paired per team in Stage 1 (mirrored across each mode).")
    ap.add_argument("--top-k", type=int, default=16, help="Top-K finalists advanced to Stage 2 full round-robin.")
    ap.add_argument("--stage2-seeds", type=int, default=1, help="Mirrored seeds per pair & mode in Stage 2.")
    ap.add_argument("--modes", default="cts,ots", help="Comma-separated modes: cts, ots, or cts,ots.")
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="Policy sampling temperature (0.0 = greedy argmax; e.g. 0.5 for stochastic diversity).")
    ap.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--batch-games", type=int, default=128)
    ap.add_argument("--seed", type=int, default=20261206)
    ap.add_argument("--out", type=Path, default=ROOT / "build/md_team_pool_ranking.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    pk = load_pikapro()
    from pikapro.rl import VecEnv, action_table

    own_path = args.include_own_team if (args.include_own_team and str(args.include_own_team).strip()) else None
    if own_path is not None and not own_path.is_file():
        own_path = None

    entries = load_pool_entries(
        args.pool,
        pk,
        spread_filter=args.spread_filter,
        dedupe_by_family=not args.no_dedupe_family,
        include_own_team=own_path,
        max_teams=(args.max_teams if args.max_teams > 0 else None),
    )
    modes = [m.strip().lower() for m in args.modes.split(",") if m.strip().lower() in ("cts", "ots")]
    require(bool(modes), "Must specify at least one of cts, ots")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    probe = VecEnv(
        FORMAT, n=1, teams=((entries[0]["packed_team"], entries[1]["packed_team"]),),
        threads=1, masks="joint", opponent="external", reward="terminal", hp="percent",
    )
    layout = SlotObservation.from_columns(probe.observation["columns"])
    slot_size = pk.ActionSpace(FORMAT).slot_size
    del probe

    raw_ckpt = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    mcfg = raw_ckpt["config"]
    layout = layout.configured(mcfg)
    model = NativeSlotPolicyV2(
        layout, action_table(FORMAT), slot_size,
        width=int(mcfg["width"]), cond_dim=int(mcfg["cond_dim"]),
    ).to(device).eval()
    model.load_state_dict(raw_ckpt["model"], strict=True)

    n = len(entries)
    tier_counts = Counter(e["spread_tier"] for e in entries)
    print(
        f"[pool-eval] reg={REGULATION.code} ckpt={args.checkpoint.name} ({parameter_hash(model)[:12]}) "
        f"device={device} teams={n} tiers={dict(tier_counts)} modes={modes}",
        flush=True,
    )

    # Stage 1: balanced mirrored random opponent schedule
    rng = np.random.default_rng(args.seed)
    opp_k = min(max(args.stage1_opponents, 1), n - 1)
    stage1_pairs_set: set[tuple[int, int]] = set()
    for i in range(n):
        perm = rng.permutation(n)
        added = 0
        for j in perm:
            jj = int(j)
            if jj == i:
                continue
            a, b = (i, jj) if i < jj else (jj, i)
            if (a, b) not in stage1_pairs_set:
                stage1_pairs_set.add((a, b))
                added += 1
                if added >= opp_k:
                    break
    stage1_matchups: list[tuple[int, int, str, int]] = []
    seed_cursor = args.seed + 1000
    for a, b in sorted(stage1_pairs_set):
        for mode in modes:
            stage1_matchups.append((a, b, mode, seed_cursor))
            stage1_matchups.append((b, a, mode, seed_cursor))
            seed_cursor += 1

    print(f"[pool-eval] Stage 1: {len(stage1_matchups)} mirrored games across {n} teams...", flush=True)
    t_s1 = time.perf_counter()
    s1_results = run_matchup_batch(
        model, layout, entries, stage1_matchups,
        device=device, threads=args.threads, batch_games=args.batch_games,
        temperature=args.temperature,
    )
    s1_table = summarize_results(entries, s1_results)
    s1_elapsed = time.perf_counter() - t_s1
    print(
        f"[pool-eval] Stage 1 done in {s1_elapsed:.1f}s ({3600.0 * len(s1_results) / max(s1_elapsed, 1e-6):,.0f} gph)",
        flush=True,
    )

    # Stage 2: Full mirrored round-robin among Top-K finalists (+ own team if present)
    top_k = min(max(args.top_k, 2), n)
    finalist_indices = [r["pool_index"] for r in s1_table[:top_k]]
    for idx, e in enumerate(entries):
        if e.get("is_own_team") and idx not in finalist_indices:
            finalist_indices.append(idx)

    stage2_matchups: list[tuple[int, int, str, int]] = []
    for ai in range(len(finalist_indices)):
        for bi in range(ai + 1, len(finalist_indices)):
            a, b = finalist_indices[ai], finalist_indices[bi]
            for s_idx in range(args.stage2_seeds):
                for mode in modes:
                    stage2_matchups.append((a, b, mode, seed_cursor + s_idx))
                    stage2_matchups.append((b, a, mode, seed_cursor + s_idx))
                seed_cursor += 1

    print(
        f"[pool-eval] Stage 2: {len(stage2_matchups)} full round-robin mirrored games among "
        f"{len(finalist_indices)} finalists...",
        flush=True,
    )
    t_s2 = time.perf_counter()
    s2_results = run_matchup_batch(
        model, layout, entries, stage2_matchups,
        device=device, threads=args.threads, batch_games=args.batch_games,
        temperature=args.temperature,
    )
    s2_table = summarize_results(entries, s2_results, subset_indices=finalist_indices)
    s2_elapsed = time.perf_counter() - t_s2
    print(
        f"[pool-eval] Stage 2 done in {s2_elapsed:.1f}s ({3600.0 * len(s2_results) / max(s2_elapsed, 1e-6):,.0f} gph)",
        flush=True,
    )

    own_s1 = next((r for r in s1_table if r["is_own_team"]), None)
    own_s2 = next((r for r in s2_table if r["is_own_team"]), None)

    report = {
        "schema": "md-team-pool-ranking-v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "regulation": REGULATION.code,
        "format_id": REGULATION.doubles_format,
        "pikapro_version": pk.__version__,
        "checkpoint": {
            "path": str(args.checkpoint),
            "file_sha256": file_hash(args.checkpoint),
            "model_param_sha256": parameter_hash(model),
        },
        "settings": {
            "pool": str(args.pool),
            "spread_filter": args.spread_filter,
            "dedupe_by_family": not args.no_dedupe_family,
            "modes": modes,
            "temperature": args.temperature,
            "stage1_opponents": opp_k,
            "stage1_games": len(s1_results),
            "stage2_finalists": len(finalist_indices),
            "stage2_seeds": args.stage2_seeds,
            "stage2_games": len(s2_results),
            "seed": args.seed,
            "device": device,
        },
        "pool_summary": {
            "teams_evaluated": n,
            "by_spread_tier": dict(tier_counts),
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        },
        "own_team_summary": {
            "stage1": own_s1,
            "stage2_round_robin": own_s2,
        },
        "stage2_finalists_ranking": s2_table,
        "stage1_full_ranking": s1_table,
    }
    write_json(args.out, report)

    print("\n=== STAGE 2 TOP FINALISTS (Full Mirrored Round-Robin) ===", flush=True)
    for r in s2_table[:15]:
        tag = " [OWN SWITCH TEAM]" if r["is_own_team"] else ""
        print(
            f"  #{r['rank']:2d} | WR={r['win_rate']*100:5.1f}% [{r['ci95_low']*100:4.1f}-{r['ci95_high']*100:4.1f}%] "
            f"BT={r['bt_elo']:6.1f} | EV={r['exact_ev_mons']}/6 | {r['team_id']}{tag} | {', '.join(r['species'])}",
            flush=True,
        )
    if own_s1 is not None:
        print(
            f"\nOwn Switch team Stage 1 rank: #{own_s1['rank']}/{n} "
            f"(WR={own_s1['win_rate']*100:.1f}%, BT={own_s1['bt_elo']:.1f}) | "
            f"Stage 2 rank: #{own_s2['rank']}/{len(s2_table)} (WR={own_s2['win_rate']*100:.1f}%, BT={own_s2['bt_elo']:.1f})",
            flush=True,
        )
    print(f"Saved report to {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
