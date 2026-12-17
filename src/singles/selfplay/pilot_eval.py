"""Schedules and statistics for the frozen M-D Singles pilot evaluation protocol.

Pure functions (no server, no torch) so the schedule and intervals in
``config/selfplay/md_singles_pilot_eval_protocol_v1.json`` can be unit-tested.
"""
from __future__ import annotations

import math
from itertools import combinations
from typing import Any, Iterable

import numpy as np


def shuffle_packed(packed: str, perm: Iterable[int]) -> str:
    """Reorder a packed six-Pokemon Showdown team (members separated by ``]``)."""
    mons = packed.split("]")
    order = [int(i) for i in perm]
    if sorted(order) != list(range(len(mons))):
        raise ValueError(f"Permutation {order} does not cover {len(mons)} team members")
    return "]".join(mons[i] for i in order)


def team_perm(base_seed: int, *key: int) -> list[int]:
    """Six-member order for one team in one game, fixed by the protocol seed and the game key."""
    return [int(i) for i in np.random.default_rng([int(base_seed), *map(int, key)]).permutation(6)]


def dev_pair_schedule(teams: list[dict[str, Any]], base_seed: int) -> list[dict[str, Any]]:
    """All unordered dev-family pairings, two legs each, with matched per-team shuffles.

    Leg 0: A pilots team i, B pilots team j. Leg 1: swapped. ``game_index`` is stable across
    matchups, so every matchup run with the same ``base_seed`` sees identical teams and orders.
    """
    ordered = sorted(teams, key=lambda t: int(t["panel_index"]))
    games: list[dict[str, Any]] = []
    for pair_idx, (ti, tj) in enumerate(combinations(ordered, 2)):
        for leg in (0, 1):
            a_team, b_team = (ti, tj) if leg == 0 else (tj, ti)
            a_perm = team_perm(base_seed, pair_idx, leg, int(a_team["panel_index"]))
            b_perm = team_perm(base_seed, pair_idx, leg, int(b_team["panel_index"]))
            games.append({
                "game_index": len(games),
                "pair_idx": pair_idx,
                "leg": leg,
                "a_team_id": a_team["team_id"],
                "b_team_id": b_team["team_id"],
                "a_family": a_team["family_id"],
                "b_family": b_team["family_id"],
                "a_cohort": a_team["cohort"],
                "b_cohort": b_team["cohort"],
                "pair_cohort": a_team["cohort"] if a_team["cohort"] == b_team["cohort"] else "mixed",
                "a_packed": shuffle_packed(a_team["packed_team"], a_perm),
                "b_packed": shuffle_packed(b_team["packed_team"], b_perm),
                "a_species": [a_team["species"][i] for i in a_perm],
                "b_species": [b_team["species"][i] for i in b_perm],
                "a_challenges": True,
            })
    return games


def fixed_team_schedule(owner_packed: str, owner_species: list[str], teams: list[dict[str, Any]],
                        base_seed: int, repeats: int) -> list[dict[str, Any]]:
    """Owner's team (player A) against each dev team (player B), ``repeats`` times, alternating seats."""
    ordered = sorted(teams, key=lambda t: int(t["panel_index"]))
    games: list[dict[str, Any]] = []
    for team in ordered:
        for rep in range(repeats):
            a_perm = team_perm(base_seed, 9000 + rep, int(team["panel_index"]), 0)
            b_perm = team_perm(base_seed, 9000 + rep, int(team["panel_index"]), 1)
            games.append({
                "game_index": len(games),
                "pair_idx": int(team["panel_index"]),
                "leg": rep,
                "a_team_id": "owner_fixed_team",
                "b_team_id": team["team_id"],
                "a_family": "owner_fixed_team",
                "b_family": team["family_id"],
                "a_cohort": "owner",
                "b_cohort": team["cohort"],
                "pair_cohort": team["cohort"],
                "a_packed": shuffle_packed(owner_packed, a_perm),
                "b_packed": shuffle_packed(team["packed_team"], b_perm),
                "a_species": [owner_species[i] for i in a_perm],
                "b_species": [team["species"][i] for i in b_perm],
                "a_challenges": rep % 2 == 0,
            })
    return games


def wilson_ci95(score: float, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total <= 0:
        return (0.0, 1.0)
    p = score / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total)
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def _family_weights(families: list[str], reps: int, seed: int) -> tuple[dict[str, int], np.ndarray]:
    uniq = sorted(set(families))
    index = {f: i for i, f in enumerate(uniq)}
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(uniq), size=(reps, len(uniq)))
    counts = np.zeros((reps, len(uniq)), dtype=np.float64)
    for r in range(reps):
        np.add.at(counts[r], draws[r], 1.0)
    return index, counts


def family_bootstrap_ci95(values: list[float], fam_a: list[str], fam_b: list[str], *,
                          reps: int = 4000, seed: int = 20261207) -> tuple[float, float]:
    """95% percentile interval of a mean, resampling families; game weight = count(a) * count(b).

    A family that only ever appears on one side (the owner's fixed team) is held fixed, since
    every game contains it.
    """
    vals = np.asarray(values, dtype=np.float64)
    if len(vals) == 0:
        return (0.0, 1.0)
    fixed = {f for f in set(fam_a) | set(fam_b)
             if all(f in (x, y) for x, y in zip(fam_a, fam_b, strict=True))}
    pool = sorted((set(fam_a) | set(fam_b)) - fixed)
    if not pool:
        m = float(vals.mean())
        return (round(m, 4), round(m, 4))
    index, counts = _family_weights(pool, reps, seed)
    ones = np.ones(reps)
    wa = np.stack([ones if f in fixed else counts[:, index[f]] for f in fam_a], axis=1)
    wb = np.stack([ones if f in fixed else counts[:, index[f]] for f in fam_b], axis=1)
    w = wa * wb
    tot = w.sum(axis=1)
    ok = tot > 0
    means = (w[ok] * vals[None, :]).sum(axis=1) / tot[ok]
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (round(float(lo), 4), round(float(hi), 4))


def pair_cluster_bootstrap_ci95(values: list[float], pair_ids: list[int], *,
                                reps: int = 4000, seed: int = 20261207) -> tuple[float, float]:
    """95% percentile interval resampling pairings (both legs of a pairing move together)."""
    by_pair: dict[int, list[float]] = {}
    for v, p in zip(values, pair_ids, strict=True):
        by_pair.setdefault(int(p), []).append(float(v))
    sums = np.asarray([sum(v) for v in by_pair.values()], dtype=np.float64)
    ns = np.asarray([len(v) for v in by_pair.values()], dtype=np.float64)
    if len(sums) == 0:
        return (0.0, 1.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), size=(reps, len(sums)))
    means = sums[idx].sum(axis=1) / ns[idx].sum(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (round(float(lo), 4), round(float(hi), 4))


def summarize_scores(rows: list[dict[str, Any]], *, key: str = "score_a", seed: int = 20261207) -> dict[str, Any]:
    """Win/draw/loss, technical failures, and the three protocol intervals for player A."""
    vals = [float(r[key]) for r in rows]
    n = len(vals)
    score = float(sum(vals))
    out: dict[str, Any] = {
        "games": n,
        "wins_a": sum(1 for r in rows if r.get("outcome_a") == "win"),
        "draws": sum(1 for r in rows if r.get("outcome_a") == "draw"),
        "losses_a": sum(1 for r in rows if r.get("outcome_a") == "loss"),
        "technical_failures": sum(1 for r in rows if r.get("technical_failure")),
        "score_a": round(score / max(n, 1), 4),
        "wilson_ci95_a": list(wilson_ci95(score, n)),
        "pair_cluster_ci95_a": list(pair_cluster_bootstrap_ci95(vals, [r["pair_idx"] for r in rows], seed=seed)),
        "family_bootstrap_ci95_a": list(family_bootstrap_ci95(
            vals, [r["a_family"] for r in rows], [r["b_family"] for r in rows], seed=seed)),
    }
    cohorts: dict[str, list[float]] = {}
    for r in rows:
        cohorts.setdefault(r["pair_cohort"], []).append(float(r[key]))
    out["by_cohort"] = {
        c: {"games": len(v), "score_a": round(sum(v) / len(v), 4), "wilson_ci95_a": list(wilson_ci95(sum(v), len(v)))}
        for c, v in sorted(cohorts.items())
    }
    return out


def paired_difference(rows_x: list[dict[str, Any]], rows_y: list[dict[str, Any]], *,
                      seed: int = 20261207) -> dict[str, Any]:
    """Mean of (x - y) on matched games (same ``game_index``), with the family bootstrap interval."""
    by_x = {int(r["game_index"]): r for r in rows_x}
    by_y = {int(r["game_index"]): r for r in rows_y}
    common = sorted(set(by_x) & set(by_y))
    diffs = [float(by_x[g]["score_a"]) - float(by_y[g]["score_a"]) for g in common]
    fa = [by_x[g]["a_family"] for g in common]
    fb = [by_x[g]["b_family"] for g in common]
    mean = float(np.mean(diffs)) if diffs else 0.0
    return {
        "matched_games": len(common),
        "mean_difference": round(mean, 4),
        "family_bootstrap_ci95": list(family_bootstrap_ci95(diffs, fa, fb, seed=seed)) if diffs else [0.0, 0.0],
    }
