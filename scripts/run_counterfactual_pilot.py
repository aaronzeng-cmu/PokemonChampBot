#!/usr/bin/env python3
"""Create or execute the bounded counterfactual-Q pilot.

The pilot is explicit about its factorial budget: states x actions x common
future seeds x opponent policies.  Without ``--execute`` this command only
writes the specification.  With ``--execute`` it uses the pinned local
Showdown checkout to generate *real serialized battle states*, derives the
agent-perspective typed observations and legal action records, and runs the
full factorial through :class:`StateForkCollector`.

The generated-source mode is deliberately marked in the report: it is a
simulator pilot, not a replacement for a replay/live state provider.  Every
row still carries the exact simulator snapshot, observation, masks, roster,
and provenance needed by the fork-Q trainer/evaluator.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from poke_env.data.gen_data import GenData

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.data.log_tracker import LogStateTracker, project_first_person  # noqa: E402
from src.core.data.move_utils import canonical_move_list  # noqa: E402
from src.core.data.roster_profile import build_match_rosters  # noqa: E402
from src.core.data.state_tokenizer import encode_log_state, push_trajectory  # noqa: E402
from src.core.data.typed_vocab import vocab_fingerprint  # noqa: E402
from src.core.data.perspective import stable_seed_int  # noqa: E402
from src.core.training.data_contract import build_feature_contract  # noqa: E402
from src.doubles.battle.move_order import (  # noqa: E402
    apply_joint_slot1_mask_numpy,
    encode_move_action_index,
)
from src.doubles.data.action_space_spec import move_default_target_offset  # noqa: E402
from src.doubles.data.live_log_bridge import (  # noqa: E402
    replay_view_at_turn_start,
)
from src.doubles.planning.meta_database import MetaDatabase  # noqa: E402
from src.doubles.rl.state_fork_collector import (  # noqa: E402
    CounterfactualCandidate,
    CounterfactualSource,
    ShowdownBattleBridge,
    ShowdownForkBackend,
    SimulatorPin,
    StateForkCollector,
    legality_mask_hash,
    verify_simulator_pin,
    write_jsonl,
)
from src.doubles.rl.policy_registry import (  # noqa: E402
    PolicyRegistry,
    build_policy_context,
)
from src.doubles.rl.counterfactual_strata import snapshot_strata  # noqa: E402


_SUPPORTED_POLICY_STYLES = {
    "first",
    "last",
    "random",
    "base-power",
    "pivot",
    # Generation-only style.  This delegates to Showdown's native damage
    # evaluator and is intentionally not accepted as an agent candidate
    # policy (the registry adapter still owns that distinction).
    "max-damage",
}
_PIVOT_MOVES = frozenset({"uturn", "voltswitch", "flipturn", "partingshot"})
# A legal-diverse continuation deliberately prefers a defensive action when
# one is available.  This is a collection control only; it is never treated
# as a competitive policy or as a substitute for simulator-native MaxDamage.
_PROTECT_MOVES = frozenset(
    {
        "protect", "detect", "banefulbunker", "kingsshield", "spikyshield",
        "silktrap", "obstruct", "burningbulwark", "wideguard", "quickguard",
        "craftyshield",
    }
)
_MOVE_BASE_POWER: dict[str, int] | None = None
_PHASE_NAMES = ("early", "middle", "late")


def _parse_quota_spec(value: str, *, option: str) -> dict[str, int]:
    """Parse ``name=count`` quota options used by source-state selection."""

    result: dict[str, int] = {}
    text = str(value or "").strip()
    if not text:
        return result
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise SystemExit(f"{option} entries must be name=count, got {item!r}")
        name, raw_count = (part.strip().casefold() for part in item.split("=", 1))
        if not name:
            raise SystemExit(f"{option} contains an empty quota name")
        try:
            count = int(raw_count)
        except ValueError as exc:
            raise SystemExit(f"{option} count must be an integer, got {raw_count!r}") from exc
        if count < 0:
            raise SystemExit(f"{option} counts must be non-negative")
        result[name] = count
    return result


def _source_phase(source: CounterfactualSource) -> str:
    """Map a simulator turn to a coarse early/middle/late source phase."""

    snapshot = source.snapshot if isinstance(source.snapshot, dict) else {}
    try:
        turn = int(snapshot.get("turn") or 0)
    except (TypeError, ValueError):
        turn = 0
    if turn <= 2:
        return "early"
    if turn <= 8:
        return "middle"
    return "late"


def _quota_matches(name: str, *, phase: str, strata: set[str]) -> bool:
    """Match friendly quota aliases to canonical source coverage strata."""

    name = str(name).casefold().replace("-", "_")
    if name in _PHASE_NAMES:
        return phase == name
    aliases = {
        "forced_switch": {"single_forced_switch", "double_forced_switch"},
        "forced": {"single_forced_switch", "double_forced_switch"},
        "voluntary_switch": {"voluntary_switch_eligible"},
        "switch": {"single_forced_switch", "double_forced_switch", "voluntary_switch_eligible"},
        "pivot": {"pivot_history"},
        "lowhp": {"low_hp"},
        "choice_lock": {"choice_lock"},
        "end_game": {"endgame"},
    }
    return bool(strata & aliases.get(name, {name}))


def _should_capture_source(
    source: CounterfactualSource,
    *,
    phase: str,
    strata: set[str],
    selected_count: int,
    target_count: int,
    phase_counts: dict[str, int],
    strata_counts: dict[str, int],
    phase_quotas: dict[str, int],
    strata_quotas: dict[str, int],
) -> tuple[bool, list[str]]:
    """Choose quota-matching states before ordinary backfill states.

    Quotas are intentionally per battle and are a *selection* policy, not a
    fabricated-label policy.  If a battle ends before a quota appears, the
    report records the unmet quota and the caller never manufactures a row.
    """

    del source  # retained in the signature for call-site readability
    quotas = [("phase", key, value) for key, value in phase_quotas.items()]
    quotas.extend(("strata", key, value) for key, value in strata_quotas.items())
    unmet = [
        key
        for kind, key, value in quotas
        if value > 0
        and (phase_counts if kind == "phase" else strata_counts).get(key, 0) < value
    ]
    if selected_count >= target_count:
        return False, unmet
    if not quotas:
        return True, unmet
    matching_unmet = [
        key
        for key in unmet
        if _quota_matches(key, phase=phase, strata=strata)
    ]
    if matching_unmet:
        return True, unmet
    # Wait for prioritized strata while they can still appear.  Once all
    # quotas are met, fill the requested per-battle budget with the next
    # available states.  A battle that ends early is reported as incomplete.
    if not unmet:
        return True, unmet
    return False, unmet


def _parse_policy_styles(value: str, *, expected: int, option: str) -> tuple[str, ...]:
    styles = tuple(item.strip().casefold() for item in str(value).split(",") if item.strip())
    if len(styles) != expected:
        raise SystemExit(
            f"{option} must contain exactly {expected} comma-separated styles; got {len(styles)}"
        )
    unknown = sorted(set(styles) - _SUPPORTED_POLICY_STYLES)
    if unknown:
        raise SystemExit(
            f"{option} contains unsupported styles {unknown}; "
            f"choose from {sorted(_SUPPORTED_POLICY_STYLES)}"
        )
    return styles


def _move_base_power(move_id: str) -> int:
    global _MOVE_BASE_POWER
    if _MOVE_BASE_POWER is None:
        data = GenData.from_gen(9)
        _MOVE_BASE_POWER = {
            str(key): int(value.get("basePower") or 0)
            for key, value in data.moves.items()
            if isinstance(value, dict)
        }
    return int(_MOVE_BASE_POWER.get(str(move_id), 0))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", type=int, default=64)
    parser.add_argument(
        "--battles",
        type=int,
        default=0,
        help="Optional exact number of independent generated battles; use with --states-per-battle",
    )
    parser.add_argument(
        "--states-per-battle",
        type=int,
        default=1,
        help="Maximum source states per battle when --battles is set",
    )
    parser.add_argument("--actions", type=int, default=6)
    parser.add_argument("--future-seeds", type=int, default=4)
    parser.add_argument(
        "--adaptive-future-seeds",
        type=int,
        default=0,
        help=(
            "Additional future seeds to run for a source/opponent when the initial "
            "candidate means are tied; zero disables adaptive extension"
        ),
    )
    parser.add_argument(
        "--tie-tolerance",
        type=float,
        default=0.05,
        help="Absolute return-mean range considered tied for adaptive seeds",
    )
    parser.add_argument("--opponent-policies", type=int, default=2)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument(
        "--censored-horizon",
        type=int,
        default=32,
        help=(
            "Extended horizon for a source/opponent surface when any base fork is censored; "
            "use 0 to disable adaptive horizon extension"
        ),
    )
    parser.add_argument(
        "--max-state-requests",
        type=int,
        default=0,
        help=(
            "Maximum actionable/wait requests visited per generated battle while selecting "
            "quota states (0 derives a bounded limit from states-per-battle)"
        ),
    )
    parser.add_argument(
        "--phase-quotas",
        default="",
        help="Optional per-battle early/middle/late quotas, e.g. early=1,middle=1,late=1",
    )
    parser.add_argument(
        "--strata-quotas",
        default="",
        help=(
            "Optional per-battle coverage quotas, e.g. forced_switch=1,pivot=1,endgame=1; "
            "aliases are resolved against counterfactual_strata"
        ),
    )
    parser.add_argument("--wall-clock-cap", type=float, default=30.0)
    parser.add_argument("--out-dir", type=Path, default=Path("models/experiments/counterfactual_pilot_v1"))
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Generate simulator source states and launch the full factorial pilot",
    )
    parser.add_argument("--simulator-root", type=Path, default=Path("..") / "pokemon-showdown")
    parser.add_argument("--pin", type=Path, default=Path("config/simulator/pokemon_showdown.json"))
    parser.add_argument("--p1-team", type=Path, default=None)
    parser.add_argument("--p2-team", type=Path, default=None)
    parser.add_argument("--typed-vocab", type=Path, default=Path("config/datasets/reg_mb_typed_vocab_v2.json"))
    parser.add_argument("--agent-side", choices=("p1", "p2"), default="p1")
    parser.add_argument(
        "--battle-id-prefix",
        default="pilot_battle",
        help="Prefix for generated battle IDs (use a unique value when merging runs)",
    )
    parser.add_argument("--seed-base", type=int, default=20260828)
    parser.add_argument("--agent-policy-id", default="builtin:legal-first-v1")
    parser.add_argument(
        "--agent-policy-style",
        default="first",
        help="Deterministic generated-state continuation style for the agent",
    )
    parser.add_argument(
        "--opponent-policy-styles",
        default="first,last",
        help="Comma-separated styles for the labelled opponent-policy arms",
    )
    parser.add_argument(
        "--generation-policy-styles",
        default="first,first",
        help="Comma-separated p1,p2 styles used to advance source battles",
    )
    parser.add_argument(
        "--generation-policy-ids",
        default=None,
        help=(
            "Optional comma-separated registry IDs for generated source-battle p1,p2 actions; "
            "when set, checkpoint/native callbacks replace the heuristic styles"
        ),
    )
    parser.add_argument(
        "--team-orders",
        default="1234,1256,1356,3456",
        help="Comma-separated four-slot team-preview orders cycled per battle",
    )
    parser.add_argument("--agent-checkpoint", default=None)
    parser.add_argument(
        "--policy-registry",
        type=Path,
        default=Path("config/counterfactual/policy_registry_v2.json"),
        help="MC-authoritative registry used to bind every fork row to policy/team provenance",
    )
    parser.add_argument(
        "--target-policy-id",
        default=None,
        help="Frozen target ID recorded in the experiment metadata (defaults to registry target)",
    )
    parser.add_argument(
        "--opponent-policy-ids",
        default=None,
        help=(
            "Optional comma-separated registry IDs for the two opponent arms; "
            "the current local driver can execute built-in legal callbacks only"
        ),
    )
    parser.add_argument(
        "--policy-device",
        default="cpu",
        help="Torch/SB3 device used when a registry checkpoint is the effective callback policy",
    )
    parser.add_argument("--no-wall-clock-cap", action="store_true")
    parser.add_argument("--verbose", action="store_true", help="Print each generated source/candidate set")
    args = parser.parse_args()
    for name in ("states", "actions", "future_seeds", "opponent_policies"):
        if getattr(args, name) <= 0:
            raise SystemExit(f"--{name.replace('_', '-')} must be positive")
    if args.battles < 0:
        raise SystemExit("--battles must be non-negative")
    if args.states_per_battle <= 0:
        raise SystemExit("--states-per-battle must be positive")
    if args.horizon <= 0 or args.wall_clock_cap <= 0:
        raise SystemExit("--horizon and --wall-clock-cap must be positive")
    if args.censored_horizon < 0 or (
        args.censored_horizon and args.censored_horizon < args.horizon
    ):
        raise SystemExit("--censored-horizon must be 0 or at least --horizon")
    if args.max_state_requests < 0:
        raise SystemExit("--max-state-requests must be non-negative")
    if args.adaptive_future_seeds < 0:
        raise SystemExit("--adaptive-future-seeds must be non-negative")
    if args.tie_tolerance < 0:
        raise SystemExit("--tie-tolerance must be non-negative")
    if not str(args.battle_id_prefix).strip():
        raise SystemExit("--battle-id-prefix must not be empty")
    if str(args.agent_policy_style).casefold() not in _SUPPORTED_POLICY_STYLES:
        raise SystemExit(
            "--agent-policy-style must be one of "
            f"{sorted(_SUPPORTED_POLICY_STYLES)}"
        )
    opponent_styles = _parse_policy_styles(
        args.opponent_policy_styles,
        expected=args.opponent_policies,
        option="--opponent-policy-styles",
    )
    generation_styles = _parse_policy_styles(
        args.generation_policy_styles,
        expected=2,
        option="--generation-policy-styles",
    )
    generation_policy_ids = tuple(
        item.strip()
        for item in str(args.generation_policy_ids or "").split(",")
        if item.strip()
    )
    if generation_policy_ids and len(generation_policy_ids) != 2:
        raise SystemExit(
            "--generation-policy-ids must contain exactly two comma-separated IDs"
        )
    team_orders = tuple(item.strip() for item in str(args.team_orders).split(",") if item.strip())
    if not team_orders:
        raise SystemExit("--team-orders must contain at least one order")
    for order in team_orders:
        if len(order) != 4 or len(set(order)) != 4 or any(char not in "123456" for char in order):
            raise SystemExit(
                "--team-orders entries must be four distinct roster positions from 1-6"
            )
    phase_quotas = _parse_quota_spec(args.phase_quotas, option="--phase-quotas")
    unknown_phases = sorted(set(phase_quotas) - set(_PHASE_NAMES))
    if unknown_phases:
        raise SystemExit(
            f"--phase-quotas contains unknown phases {unknown_phases}; choose from {_PHASE_NAMES}"
        )
    strata_quotas = _parse_quota_spec(args.strata_quotas, option="--strata-quotas")
    target_states = (
        args.battles * args.states_per_battle if args.battles else args.states
    )
    expected = target_states * args.actions * args.future_seeds * args.opponent_policies
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    registry_path = args.policy_registry.resolve()
    registry_target_id = None
    if registry_path.is_file():
        try:
            registry_payload = json.loads(registry_path.read_text(encoding="utf-8"))
            if isinstance(registry_payload, dict):
                registry_target_id = registry_payload.get("target_policy_id")
        except (OSError, json.JSONDecodeError):
            # Execution performs the strict registry validation; keep dry-run
            # useful enough to show the requested path even if it is absent.
            registry_target_id = None
    resolved_opponent_ids = (
        [item.strip() for item in str(args.opponent_policy_ids).split(",") if item.strip()]
        if args.opponent_policy_ids
        else [f"builtin:legal-{style}-v1" for style in opponent_styles]
    )
    spec = {
        "schema_version": 2,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "states": target_states,
        "requested_battles": args.battles or None,
        "states_per_battle": args.states_per_battle if args.battles else None,
        "actions_per_state": args.actions,
        "common_future_seeds_per_action": args.future_seeds,
        "adaptive_future_seeds_per_tied_action": args.adaptive_future_seeds,
        "tie_tolerance": args.tie_tolerance,
        "opponent_policies": args.opponent_policies,
        "horizon_turns": args.horizon,
        "censored_horizon_turns": args.censored_horizon or None,
        "max_state_requests_per_battle": args.max_state_requests or None,
        "phase_quotas": phase_quotas,
        "strata_quotas": strata_quotas,
        "wall_clock_cap_seconds": args.wall_clock_cap,
        "planned_rollouts": expected,
        "expected_rollouts": expected,
        "max_expected_rollouts": None,
        "candidate_count_is_upper_bound": False,
        "candidate_policy": {
            "ordinary_move": "bounded_evenly_spaced",
            "forced_switch": "all_legal_joint_candidates",
        },
        "agent_side": args.agent_side,
        "orientation_support": "p1_or_p2",
        "battle_id_prefix": str(args.battle_id_prefix).strip(),
        "agent_policy_style": str(args.agent_policy_style).casefold(),
        "agent_policy_id": str(args.agent_policy_id),
        "opponent_policy_styles": list(opponent_styles),
        "policy_registry": str(registry_path),
        "target_policy_id": str(args.target_policy_id or registry_target_id or ""),
        "opponent_policy_ids": resolved_opponent_ids,
        "generation_policy_styles": list(generation_styles),
        "generation_policy_ids": list(generation_policy_ids),
        "team_orders": list(team_orders),
        "split_unit": "source_battle_id",
        "censored_policy": "mark_censored_and_exclude_from_terminal_return_ranking",
        "action_record": "canonical slot0/slot1 IDs plus exact Showdown choice and legality mask hash",
        "source_record": "tokens, both masks, roster, force_switch, request_type, snapshot, contract/vocabulary hashes",
        "opponent_policy_mixture": "each policy is recorded per rollout; do not pool unlabeled policies",
        "execution": "driver_required" if not args.execute else "local_showdown_driver",
    }
    path = out_dir / "pilot_spec.json"
    path.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    if not args.execute:
        print(json.dumps({"spec": str(path), **spec}, indent=2))
        return

    if args.p1_team is None or args.p2_team is None:
        raise SystemExit(
            "--execute requires --p1-team and --p2-team. "
            "These teams seed valid simulator source states; no synthetic rows are accepted."
        )
    if args.opponent_policies != 2:
        raise SystemExit(
            "the local generated pilot has two fixed continuation policies; "
            "use --opponent-policies 2"
        )
    if not args.typed_vocab.is_file():
        raise SystemExit(f"typed vocabulary not found: {args.typed_vocab}")

    result = _execute_pilot(args, spec, out_dir, path)
    print(json.dumps(result, indent=2))


def _side_request(request: dict, side: str) -> dict | None:
    for item in request.get("sides", []):
        if item and item.get("id") == side:
            return item
    return None


def _request_summary(request: dict) -> dict:
    return dict(request.get("summary") or {})


def _request_state_for_side(request: dict, side: str) -> dict:
    item = _side_request(request, side)
    if item is None:
        return {}
    return dict(item.get("request") or {})


def _side_request_kind(request: dict, side: str) -> str:
    """Return the actionable request kind for one side.

    ``Battle.requestState`` is global: while one side is forced to replace a
    fainted Pokémon, the other side receives a ``wait`` request.  Source
    observations and decoders must use the side-local payload or they can
    fabricate move/switch choices for the waiting side.
    """
    payload = _request_state_for_side(request, side)
    if payload.get("wait"):
        return "wait"
    force = [bool(value) for value in payload.get("forceSwitch") or []]
    if any(force):
        return "switch"
    if "active" in payload:
        return "move"
    if payload.get("teamPreview"):
        return "teampreview"
    return str(_request_summary(request).get("requestState") or "move")


def _effective_force_switch_flags(request: dict, side: str) -> list[bool]:
    """Return the simulator's actual forced-replacement flags for ``side``.

    Showdown uses ``requestState == 'switch'`` for both voluntary switches
    and replacements after a faint.  Only the request payload (or a fainted
    active in a transient switch request) identifies a forced slot; treating
    every switch request as forced corrupts source strata and can make a
    decoder emit the wrong pass/switch shape.
    """
    payload = _request_state_for_side(request, side)
    force = [bool(value) for value in payload.get("forceSwitch") or []]
    if len(force) < 2:
        force.extend([False] * (2 - len(force)))
    if any(force):
        return force[:2]
    summary = _request_summary(request)
    if _side_request_kind(request, side) != "switch":
        return [False, False]
    summary_side = next(
        (row for row in (summary.get("sides") or []) if row and row.get("id") == side),
        {},
    )
    active = list(summary_side.get("active") or [])[:2]
    derived = [
        bool(slot is not None and (slot.get("fainted") or int(slot.get("hp") or 0) <= 0))
        for slot in active
    ]
    derived.extend([False] * (2 - len(derived)))
    return derived[:2]


def _request_target_offsets(move: dict, slot_request: dict) -> list[int]:
    """Translate a Showdown request move into canonical target offsets.

    Ordinary requests include ``target``.  Hard-locked/charging requests omit
    it and mark the slot as trapped (or maybeLocked); those use the default
    target token.  A lightweight fixture may omit the field without being a
    locked request, in which case retain the normal foe offsets for backwards
    compatibility with the canonical action tests.
    """
    move_id = str(move.get("id", ""))
    # On a charge/locked turn Showdown exposes a one-move request and marks
    # the active as trapped.  That is different from an ordinary trapped
    # Pokémon with its full move list: the former must omit a target even for
    # a normally foe-targeting move (e.g. Phantom Force's second turn).
    locked_request = bool(
        slot_request.get("maybeLocked")
        or slot_request.get("lockedMove")
        or (slot_request.get("trapped") and len(slot_request.get("moves") or []) == 1)
    )
    target = str(move.get("target", "")).casefold()
    if not target:
        # ``trapped`` only forbids switching; it does not turn a foe-targeting
        # move into a self/default target.  Only an explicit lock/charge
        # request can omit a target safely.
        if locked_request:
            return [0]
        if move_default_target_offset(move_id) is not None:
            return [0]
        return [1, 2]
    if (
        locked_request
        or move_default_target_offset(move_id) is not None
        or target in {
            "self",
            "allyside",
            "allies",
            "allyteam",
            "all",
            "alladjacent",
            "alladjacentfoes",
            "foeside",
        }
    ):
        return [0]
    if "ally" in target:
        return [-1, -2]
    return [1, 2]


def _actor_target_offsets(offsets: list[int], *, pos: int) -> list[int]:
    """Remove the actor's own slot from ally-targeting candidates.

    The canonical encoding uses ``-1`` for board slot A and ``-2`` for board
    slot B, independent of which active Pokémon is issuing the move.  A move
    such as Helping Hand may target the partner but never the actor itself;
    filtering here keeps masks and Showdown fragments aligned.
    """

    self_offset = -1 if int(pos) == 0 else -2
    return [int(offset) for offset in offsets if int(offset) != self_offset]


def _available_target_offsets(
    request: dict,
    *,
    side: str,
    pos: int,
    offsets: list[int],
) -> list[int]:
    """Remove target offsets that point at an absent/fainted board slot.

    Showdown request move lists can retain both target offsets after one side
    faints.  Sending the second offset in that state yields errors such as
    ``Phantom Force needs a target``.  The canonical mask must reflect the
    current serialized active roster, while preserving default/self targets.
    """

    summary = _request_summary(request)
    sides = summary.get("sides") or []
    # Lightweight request fixtures (and a few transient Showdown payloads)
    # may omit the derived board summary entirely.  Missing board metadata is
    # not evidence that a foe target is absent; preserve the request's legal
    # offsets and let the canonical mask/choice validation decide.
    if not sides:
        return [int(offset) for offset in offsets]
    side_rows = {
        str(row.get("id")): row for row in sides if isinstance(row, dict) and row.get("id") in {"p1", "p2"}
    }
    if side not in side_rows or ("p1" if side == "p2" else "p2") not in side_rows:
        return [int(offset) for offset in offsets]
    own = list((side_rows.get(side) or {}).get("active") or [])
    opponent_side = "p2" if side == "p1" else "p1"
    opponent = list((side_rows.get(opponent_side) or {}).get("active") or [])
    result: list[int] = []
    for offset in offsets:
        offset = int(offset)
        if offset == 0 or offset not in {-2, -1, 1, 2}:
            result.append(offset)
            continue
        index = abs(offset) - 1
        rows = own if offset < 0 else opponent
        if index >= len(rows):
            continue
        target = rows[index]
        if target is None or bool(target.get("fainted")) or int(target.get("hp") or 0) <= 0:
            continue
        result.append(offset)
    return result


def _enrich_view_from_request(view, request: dict, side: str) -> None:
    """Restore the agent's known moves/items from the exact Showdown request."""
    side_request = _side_request(request, side) or {}
    payload = side_request.get("request") or {}
    active = payload.get("active") or []
    team_rows = ((payload.get("side") or {}).get("pokemon") or [])
    by_ident = {str(row.get("ident", "")).split(":", 1)[-1].strip().casefold(): row for row in team_rows}
    for pos in range(2):
        slot = f"{side}{'a' if pos == 0 else 'b'}"
        mon = view.mons.get(slot)
        slot_request = active[pos] if pos < len(active) else None
        if mon is None or not slot_request:
            continue
        move_ids = [str(move.get("id", "")) for move in slot_request.get("moves", []) if move]
        if move_ids:
            mon.moves = canonical_move_list(move_ids)
        ident = str(mon.species or "").casefold()
        row = next(
            (candidate for key, candidate in by_ident.items() if ident and ident in key),
            None,
        )
        if row is not None:
            if row.get("ability"):
                mon.ability = str(row["ability"])
                mon.ability_revealed = True
            if row.get("item"):
                mon.item = str(row["item"])
                mon.item_revealed = True


def _request_action_masks(
    request: dict,
    *,
    side: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Build canonical masks directly from Showdown's current request.

    The replay-log view is used for model tokens, but its slot bookkeeping can
    lag a same-turn replacement.  Simulator request legality is authoritative
    for counterfactual candidate validation, so masks are derived from the
    serialized request/summary rather than inferred from log lines.
    """
    summary = _request_summary(request)
    payload = _request_state_for_side(request, side)
    request_state = _side_request_kind(request, side)
    team = list((payload.get("side") or {}).get("pokemon") or [])
    switches = [
        index
        for index, row in enumerate(team, start=1)
        if not row.get("active") and "fnt" not in str(row.get("condition", "")).lower()
    ]
    summary_side = next(
        (row for row in (summary.get("sides") or []) if row and row.get("id") == side),
        {},
    )
    active_summary = list(summary_side.get("active") or [])
    force = _effective_force_switch_flags(request, side)
    has_forced_slot = any(force)
    active = payload.get("active") or []
    masks: list[np.ndarray] = []
    for pos in range(2):
        mask = np.zeros(107, dtype=bool)
        if force[pos]:
            for index in switches:
                if 0 <= index < len(mask):
                    mask[index] = True
        elif request_state == "switch" and has_forced_slot:
            # During a mixed replacement request only the flagged slot(s)
            # choose a replacement.  The surviving partner contributes an
            # explicit no-op placeholder; offering its bench switches creates
            # a Showdown choice such as ``switch 3, switch 4`` even though only
            # one Pokémon needs to switch.
            mask[0] = True
        else:
            # Showdown can leave a fainted slot's old move list in
            # ``activeRequest`` while only the surviving partner is expected
            # to submit a choice.  Represent that inactive slot with the
            # canonical no-op (0); the choice-string builder omits it rather
            # than sending an illegal literal ``pass``.
            board_slot = active_summary[pos] if pos < len(active_summary) else None
            if board_slot is not None and (
                bool(board_slot.get("fainted"))
                or int(board_slot.get("hp") or 0) <= 0
            ):
                mask[0] = True
                masks.append(mask)
                continue
            slot_request = active[pos] if pos < len(active) else None
            if slot_request is None:
                mask[0] = True
            # A trapped active can still expose its move list, but Showdown
            # rejects every voluntary switch.  Keep the mask and choice
            # fragments aligned so a checkpoint top-K decoder cannot select
            # a switch that the simulator will reject.
            if slot_request is None or not slot_request.get("trapped"):
                for index in switches:
                    if 0 <= index < len(mask):
                        mask[index] = True
            if slot_request:
                move_ids = [str(move.get("id", "")) for move in slot_request.get("moves", []) if move]
                canonical = canonical_move_list(move_ids)
                for move in slot_request.get("moves", []):
                    # Showdown's forced-move/trapped request entries may omit
                    # PP entirely.  Missing PP means "not reported", not
                    # zero PP; only an explicit zero should make a move
                    # unavailable.
                    if (
                        not move
                        or move.get("disabled")
                        or (move.get("pp") is not None and int(move.get("pp") or 0) <= 0)
                    ):
                        continue
                    move_id = str(move.get("id", ""))
                    offsets = _actor_target_offsets(
                        _request_target_offsets(move, slot_request), pos=pos
                    )
                    offsets = _available_target_offsets(
                        request, side=side, pos=pos, offsets=offsets
                    )
                    for offset in offsets:
                        action = encode_move_action_index(canonical, move_id, offset)
                        if 0 <= action < len(mask):
                            mask[action] = True
        if not bool(mask.any()):
            mask[0] = True
        masks.append(mask)
    return masks[0], masks[1]


def _join_showdown_fragments(*fragments: str, preserve_pass: bool = False) -> str:
    """Build a valid doubles choice while handling inactive-slot no-ops.

    A move request omits a faint partner from the choice list.  A forced
    switch request, however, expects the surviving partner's explicit
    ``pass`` placeholder, so callers can opt into preserving it.
    """
    if preserve_pass:
        return ", ".join(fragment or "pass" for fragment in fragments)
    active = [fragment for fragment in fragments if fragment and fragment != "pass"]
    if active:
        return ", ".join(active)
    # A completely inactive request is not normally presented by Showdown,
    # but retaining a deterministic fallback keeps the candidate schema total.
    return "pass"


def _view_and_source(
    bridge: ShowdownBattleBridge,
    *,
    battle_id: str,
    state_index: int,
    history: list[np.ndarray],
    typed_vocab: Path,
    feature_contract: dict,
    meta_db: MetaDatabase,
    agent_side: str,
) -> tuple[CounterfactualSource, object, np.ndarray, np.ndarray, dict]:
    captured = bridge.snapshot()
    state = captured["state"]
    request = bridge.request()
    summary = _request_summary(request)
    request_state = _side_request_kind(request, agent_side)
    force_flags = _effective_force_switch_flags(request, agent_side)
    force_switch = any(force_flags)
    lines = [str(line) for line in state.get("log", []) if isinstance(line, str)]
    rosters = build_match_rosters(lines)
    tracker = LogStateTracker()
    for line in lines:
        tracker.process_line(line)
    # The replay helper gives exact turn-start parity for ordinary turns.  A
    # force-switch request has no future |switch| line yet, so project the
    # tracker state directly in that case.
    view = None
    if not force_switch and int(summary.get("turn") or 0) > 0:
        view = replay_view_at_turn_start(
            lines,
            side=agent_side,
            turn=int(summary.get("turn") or 0),
            replay_id=battle_id,
            meta_db=meta_db,
        )
    if view is None:
        view = project_first_person(
            tracker.state,
            agent_side,
            rosters=rosters,
            meta_db=meta_db,
            # The prior seed included the literal p1/p2 label, so a mirrored
            # snapshot sampled different imputed moves for the same physical
            # roster.  Keep it side-neutral; battle/state/request identity is
            # sufficient to make the imputation deterministic while preserving
            # p1/p2 packet symmetry.
            rng=random.Random(stable_seed_int(battle_id, state_index, request_state)),
        )
    _enrich_view_from_request(view, request, agent_side)
    frame = encode_log_state(view, agent_side, force_switch=force_switch)
    tokens = push_trajectory(history, frame, depth=3, maxlen=2)
    mask0, mask1 = _request_action_masks(request, side=agent_side)
    source = CounterfactualSource(
        source_state_hash=str(captured["state_hash"]),
        agent_side=agent_side,
        battle_id=battle_id,
        trajectory_id=battle_id,
        source_state_id=f"{battle_id}:state_{state_index:03d}",
        tokens=tokens.tolist(),
        mask_slot0=mask0.tolist(),
        mask_slot1=mask1.tolist(),
        roster_species=tuple(view.team_roster.get(agent_side, []) or []),
        request_type=request_state,
        force_switch=force_flags,
        snapshot=state,
        feature_contract=feature_contract,
        typed_vocab_sha256=vocab_fingerprint(typed_vocab),
    )
    return source, view, mask0, mask1, request


def _action_fragments(
    request: dict,
    view,
    *,
    side: str,
    pos: int,
    mask: np.ndarray,
    force_switch: bool,
) -> dict[int, str]:
    """Map legal canonical IDs at a source state to exact Showdown fragments."""
    result: dict[int, str] = {}
    if bool(mask[0]):
        result[0] = "pass"
    side_request = _side_request(request, side) or {}
    payload = side_request.get("request") or {}
    request_state = _side_request_kind(request, side)
    summary_side = next(
        (row for row in (request.get("summary", {}).get("sides") or []) if row and row.get("id") == side),
        {},
    )
    active_summary = list(summary_side.get("active") or [])
    board_slot = active_summary[pos] if pos < len(active_summary) else None
    if request_state != "switch" and board_slot is not None and (
        bool(board_slot.get("fainted")) or int(board_slot.get("hp") or 0) <= 0
    ):
        # The simulator auto-passes a fainted active before parsing the next
        # choice.  Returning an empty fragment for ordinary move requests
        # prevents a checkpoint decoder's stale slot-B logit from becoming a
        # second explicit choice (which Showdown rejects as over-specified).
        return {0: "pass" if force_switch else ""} if bool(mask[0]) else {}
    # ``switch`` also denotes a voluntary replacement request.  In either
    # case the request surface is roster switches (not move fragments); the
    # effective force flag only controls whether pass placeholders are legal.
    if request_state == "switch":
        for index in range(1, 7):
            if bool(mask[index]):
                result[index] = f"switch {index}"
        return result
    slot_request = None
    active = payload.get("active") or []
    if pos < len(active):
        slot_request = active[pos]
    if slot_request is None or not slot_request.get("trapped"):
        for index in range(1, 7):
            if bool(mask[index]):
                result[index] = f"switch {index}"
    if slot_request is None:
        return result
    move_ids = [str(move.get("id", "")) for move in slot_request.get("moves", []) if move]
    canonical = canonical_move_list(move_ids)
    for request_index, move in enumerate(slot_request.get("moves", []), start=1):
        # A request may omit PP for forced/trapped moves.  Match
        # ``_request_action_masks``: missing PP is not evidence of zero PP;
        # only an explicit zero makes the move unavailable.
        if (
            not move
            or move.get("disabled")
            or (move.get("pp") is not None and int(move.get("pp") or 0) <= 0)
        ):
            continue
        move_id = str(move.get("id", ""))
        offsets = _actor_target_offsets(
            _request_target_offsets(move, slot_request), pos=pos
        )
        offsets = _available_target_offsets(
            request, side=side, pos=pos, offsets=offsets
        )
        for offset in offsets:
            action = encode_move_action_index(canonical, move_id, offset)
            if not (0 <= action < len(mask)) or not bool(mask[action]):
                continue
            result.setdefault(
                action,
                f"move {request_index}" if offset == 0 else f"move {request_index} {offset:+d}",
            )
    return result


class _CheckpointContinuationPolicy:
    """Adapt a registry checkpoint to the simulator's request callback.

    Showdown callbacks expose only the current request, while the BC/PPO
    decoders consume the typed trajectory observation.  This adapter rebuilds
    that observation from the exact bridge snapshot at each continuation and
    translates the selected canonical pair back to the validated Showdown
    choice string.  A failed decode falls back to the configured legal style
    rather than emitting an unvalidated command.
    """

    def __init__(
        self,
        bridge: ShowdownBattleBridge,
        *,
        side: str,
        battle_id: str,
        adapter,
        typed_vocab: Path,
        feature_contract: dict,
        meta_db: MetaDatabase,
        fallback_style: str,
    ) -> None:
        self.bridge = bridge
        self.side = side
        self.battle_id = battle_id
        self.adapter = adapter
        self.typed_vocab = typed_vocab
        self.feature_contract = feature_contract
        self.meta_db = meta_db
        self.fallback_style = fallback_style
        self.history: list[np.ndarray] = []
        self.state_index = 10_000

    def reset(self) -> None:
        """Forget continuation frames before a sibling rollout.

        A forked action/seed is restored to the same serialized source state,
        so retaining frames from a previous sibling would silently make the
        callback history depend on collection order.  The collector calls
        this hook when available before every rollout.
        """

        self.history.clear()
        self.state_index = 10_000

    def __call__(self, request: dict) -> str:
        try:
            # The caller obtained ``request`` before the other side submitted
            # its choice.  A move can synchronously update a partner's active
            # request (faint/forced replacement), so always translate against
            # the bridge's current request rather than a stale projection.
            request = self.bridge.request()
            request_state = _side_request_kind(request, self.side)
            force_switch = any(_effective_force_switch_flags(request, self.side))
            source, view, mask0, mask1, _ = _view_and_source(
                self.bridge,
                battle_id=self.battle_id,
                state_index=self.state_index,
                history=self.history,
                typed_vocab=self.typed_vocab,
                feature_contract=self.feature_contract,
                meta_db=self.meta_db,
                agent_side=self.side,
            )
            self.state_index += 1
            ranked = self.adapter.rank_joint_actions(
                source.tokens,
                mask0,
                mask1,
                top_k=1,
                force_switch=force_switch,
            )
            if ranked:
                pair = ranked[0].actions
                fragments0 = _action_fragments(
                    request,
                    view,
                    side=self.side,
                    pos=0,
                    mask=mask0,
                    force_switch=force_switch,
                )
                fragments1 = _action_fragments(
                    request,
                    view,
                    side=self.side,
                    pos=1,
                    mask=mask1,
                    force_switch=force_switch,
                )
                if pair[0] in fragments0 and pair[1] in fragments1:
                    if os.environ.get("PILOT_DEBUG_POLICY"):
                        print(
                            "[pilot] checkpoint choice",
                            self.side,
                            pair,
                            fragments0.get(pair[0]),
                            fragments1.get(pair[1]),
                            flush=True,
                        )
                    return _join_showdown_fragments(
                        fragments0[pair[0]],
                        fragments1[pair[1]],
                        preserve_pass=force_switch,
                    )
        except Exception as exc:
            if os.environ.get("PILOT_DEBUG_POLICY"):
                print(f"[pilot] checkpoint continuation fallback: {exc!r}", flush=True)
        return _legal_policy_choice(
            self.bridge.request(),
            self.side,
            style=self.fallback_style,
        )


class _SimulatorMaxDamageContinuationPolicy:
    """Continuation callback backed by Showdown's native damage evaluator.

    The callback deliberately has no Python damage model or base-power
    fallback.  ``max_damage_choice`` runs against the exact pinned simulator
    state and returns a validated Showdown choice string, including forced
    replacement choices.
    """

    def __init__(self, bridge: ShowdownBattleBridge, *, side: str) -> None:
        self.bridge = bridge
        self.side = side

    def __call__(self, request: dict) -> str:
        result = self.bridge.max_damage_choice(self.side)
        choice = str(result.get("choice") or "").strip()
        if not choice:
            raise RuntimeError(
                f"simulator-native max-damage policy returned no choice for {self.side}"
            )
        if str(result.get("contract") or "") != "showdown_max_damage_v1":
            raise RuntimeError(
                "simulator-native max-damage callback returned an unexpected decoder contract"
            )
        if os.environ.get("PILOT_DEBUG_POLICY"):
            print(
                "[pilot] max-damage choice",
                self.side,
                choice,
                "score=",
                result.get("score"),
                flush=True,
            )
        return choice


class _LegalStyleContinuationPolicy:
    """Request-derived legal control callback for opponent-action ablations."""

    def __init__(self, bridge: ShowdownBattleBridge, *, side: str, style: str) -> None:
        self.bridge = bridge
        self.side = side
        self.style = str(style)

    def reset(self) -> None:
        return None

    def __call__(self, request: dict) -> str:
        return _legal_policy_choice(
            self.bridge.request(),
            self.side,
            style=self.style,
        )


class _LegalDiverseContinuationPolicy(_LegalStyleContinuationPolicy):
    """Request-derived legal control preferring Protect/switch/target variants."""

    def __init__(self, bridge: ShowdownBattleBridge, *, side: str) -> None:
        super().__init__(bridge, side=side, style="diverse")


def _candidate_damage_score(request: dict, choice: str, *, side: str) -> int:
    """Estimate a legal candidate's raw move power for exploration only.

    This is intentionally only a candidate-surface tie breaker.  Rollout
    labels still come from the simulator's terminal result, and the
    simulator-native MaxDamage adapter remains the authoritative damaging
    opponent policy.  Switch/pass fragments receive score zero.
    """

    payload = _request_state_for_side(request, side)
    active = list(payload.get("active") or [])
    total = 0
    for position, fragment in enumerate(str(choice).split(",")[:2]):
        match = re.match(r"\s*move\s+(\d+)", fragment)
        if not match or position >= len(active):
            continue
        try:
            move_index = int(match.group(1)) - 1
            moves = list(active[position].get("moves") or [])
            if 0 <= move_index < len(moves):
                total += _move_base_power(str((moves[move_index] or {}).get("id", "")))
        except (AttributeError, TypeError, ValueError):
            continue
    return int(total)


def _candidate_records(
    request: dict,
    view,
    mask0: np.ndarray,
    mask1: np.ndarray,
    *,
    count: int,
    force_switch: bool,
    side: str = "p1",
    policy_adapter=None,
    policy_tokens=None,
) -> list[CounterfactualCandidate]:
    if side not in {"p1", "p2"}:
        raise ValueError(f"side must be p1 or p2, got {side!r}")
    fragments0 = _action_fragments(request, view, side=side, pos=0, mask=mask0, force_switch=force_switch)
    fragments1 = _action_fragments(request, view, side=side, pos=1, mask=mask1, force_switch=force_switch)
    mask_hash = legality_mask_hash(mask0, mask1)
    pairs: list[CounterfactualCandidate] = []
    for action0 in sorted(fragments0):
        constrained1 = apply_joint_slot1_mask_numpy(mask1, a0_canonical=action0, force_switch=force_switch)
        for action1 in sorted(fragments1):
            if not bool(constrained1[action1]):
                continue
            pairs.append(
                CounterfactualCandidate(
                    action0,
                    action1,
                    _join_showdown_fragments(
                        fragments0[action0],
                        fragments1[action1],
                        preserve_pass=force_switch,
                    ),
                    legal=True,
                    legality_mask_hash=mask_hash,
                )
            )
    if not pairs:
        raise RuntimeError("source has no legal joint candidates")
    # Spread the sample over the legal surface rather than taking six adjacent
    # move IDs.  Forced replacements and late-game states often have fewer
    # than the requested six actions; retain every legal candidate instead of
    # filtering those states out of the pilot.
    # Forced-switch requests have a small, safety-critical action surface and
    # the diversity protocol requires every legal replacement combination.
    # Ordinary move requests keep the bounded evenly-spaced sample so a canary
    # cannot explode as the joint move surface grows.
    if not force_switch and policy_adapter is not None and policy_tokens is not None:
        # Candidate surfaces for a checkpoint-backed target begin with its
        # legal top-K, making the collection policy-conditioned while the
        # forced-switch path above still retains every legal replacement pair.
        ranked = policy_adapter.rank_joint_actions(
            policy_tokens,
            mask0,
            mask1,
            # Reserve one slot for a deliberately damaging/exploratory legal
            # candidate.  This keeps the surface policy-conditioned without
            # collapsing it to imitation-only actions.
            top_k=min(max(1, int(count) - 1), len(pairs)),
            force_switch=False,
        )
        by_pair = {candidate.action_pair: candidate for candidate in pairs}
        selected = [
            by_pair[item.actions]
            for item in ranked
            if item.actions in by_pair
        ]
        if selected:
            remaining = [
                candidate
                for candidate in pairs
                if candidate.action_pair not in {item.action_pair for item in selected}
            ]
            if remaining:
                # ``choice`` is the authoritative simulator action string;
                # score its move fragments using Showdown's pinned Gen-9 move
                # data.  Switches/pass score zero and remain valid fallback
                # exploratory choices when no damaging move is available.
                exploratory = max(
                    remaining,
                    key=lambda candidate: (
                        _candidate_damage_score(request, candidate.choice, side=side),
                        -candidate.slot0,
                        -candidate.slot1,
                    ),
                )
                selected.append(exploratory)
            return selected
    selected_count = len(pairs) if force_switch else min(int(count), len(pairs))
    indices = np.linspace(0, len(pairs) - 1, num=selected_count, dtype=int).tolist()
    return [pairs[index] for index in indices]


def _legal_policy_choice(request: dict, side: str, *, style: str) -> str:
    """Choose a deterministic legal continuation directly from a Showdown request."""
    summary = _request_summary(request)
    request_kind = _side_request_kind(request, side)
    if request_kind == "teampreview":
        # A pivot-style continuation should actually expose pivot-capable
        # roster members to the simulator.  Keeping positions 5/6 in this
        # preview is still a legal four-Pokémon selection and makes the
        # diversity canary's pivot-history stratum observable when the team
        # contains Parting Shot / U-turn / Volt Switch / Flip Turn.
        return "team 1256" if style == "pivot" else "team 1234"
    payload = _request_state_for_side(request, side)
    if os.environ.get("PILOT_DEBUG_REQUESTS"):
        print(
            json.dumps(
                {
                    "policy_side": side,
                    "policy_style": style,
                    "summary": summary,
                    "force_switch": payload.get("forceSwitch"),
                    "active": payload.get("active"),
                },
                default=str,
            ),
            flush=True,
        )
    force = list(payload.get("forceSwitch") or [])
    if len(force) < 2:
        force.extend([False] * (2 - len(force)))
    if request_kind == "switch" and not any(force):
        summary_side = next(
            (row for row in (summary.get("sides") or []) if row and row.get("id") == side),
            {},
        )
        force = [
            bool(slot is not None and (slot.get("fainted") or int(slot.get("hp") or 0) <= 0))
            for slot in list(summary_side.get("active") or [])[:2]
        ]
        while len(force) < 2:
            force.append(False)
    team = list((payload.get("side") or {}).get("pokemon") or [])
    available_switches = [
        index
        for index, row in enumerate(team, start=1)
        if not row.get("active") and "fnt" not in str(row.get("condition", "")).lower()
    ]
    fragments: list[str] = []
    used_switches: set[int] = set()
    active = payload.get("active") or []
    summary_side = next(
        (row for row in (summary.get("sides") or []) if row and row.get("id") == side),
        {},
    )
    active_summary = list(summary_side.get("active") or [])
    for pos in range(2):
        # Do not seed from the raw request JSON: Showdown may include
        # transient bookkeeping fields whose order/value changes after a
        # restore.  The legal surface below is the reproducible state we want
        # the random guardrail to depend on.
        rng = random.Random(
            stable_seed_int(
                side,
                pos,
                str(summary.get("turn") or 0),
                request_kind,
                "|".join(str(value) for value in available_switches),
            )
        )
        if pos < len(force) and force[pos]:
            if not available_switches:
                fragments.append("pass")
            else:
                if style == "last":
                    ordered = list(reversed(available_switches))
                elif style == "random":
                    ordered = list(available_switches)
                    rng.shuffle(ordered)
                else:
                    ordered = list(available_switches)
                pick = next((candidate for candidate in ordered if candidate not in used_switches), None)
                if pick is None:
                    fragments.append("pass")
                    continue
                used_switches.add(pick)
                fragments.append(f"switch {pick}")
            continue
        slot = active[pos] if pos < len(active) else None
        board_slot = active_summary[pos] if pos < len(active_summary) else None
        if board_slot is not None and (
            bool(board_slot.get("fainted"))
            or int(board_slot.get("hp") or 0) <= 0
        ):
            # Do not send a literal pass for a fainted partner: Showdown
            # expects the choice list to contain only unfainted slots.
            fragments.append("pass" if request_kind == "switch" else "")
            continue
        if not slot:
            fragments.append("pass" if request_kind == "switch" else "")
            continue
        choices: list[str] = []
        choice_move_ids: list[str] = []
        choice_powers: list[int] = []
        for index, move in enumerate(slot.get("moves", []), start=1):
            if move and not move.get("disabled") and (
                move.get("pp") is None or int(move.get("pp") or 0) > 0
            ):
                move_id = str(move.get("id", ""))
                power = _move_base_power(move_id)
                offsets = _actor_target_offsets(
                    _request_target_offsets(move, slot), pos=pos
                )
                offsets = _available_target_offsets(
                    request, side=side, pos=pos, offsets=offsets
                )
                for offset in offsets:
                    choices.append(
                        f"move {index}" if offset == 0 else f"move {index} {offset:+d}"
                    )
                    choice_move_ids.append(move_id)
                    choice_powers.append(power)
        if not choices:
            fragments.append("pass" if request_kind == "switch" else "")
        else:
            if style == "last":
                selected = choices[-1]
            elif style == "random":
                rng = random.Random(
                    stable_seed_int(
                        side,
                        pos,
                        str(summary.get("turn") or 0),
                        request_kind,
                        "|".join(choices),
                    )
                )
                selected = rng.choice(choices)
            elif style == "base-power":
                selected_index = max(
                    range(len(choices)),
                    key=lambda index: (choice_powers[index], -index),
                )
                selected = choices[selected_index]
            elif style == "pivot":
                selected_index = next(
                    (
                        index
                        for index, move_id in enumerate(choice_move_ids)
                        if move_id in _PIVOT_MOVES
                    ),
                    0,
                )
                selected = choices[selected_index]
            elif style in {"diverse", "legal-diverse", "target-switch-protect"}:
                # Prefer a legal Protect-like action, then a voluntary switch
                # when the active slot is not trapped, and finally the last
                # move/target surface entry.  The ordering intentionally
                # differs from the first/base-power policies while remaining
                # fully request-derived and deterministic.
                protect_index = next(
                    (
                        index
                        for index, move_id in enumerate(choice_move_ids)
                        if move_id in _PROTECT_MOVES
                    ),
                    None,
                )
                if protect_index is not None:
                    selected = choices[protect_index]
                elif request_kind == "move" and not bool(slot.get("trapped")):
                    pick = next(
                        (
                            candidate
                            for candidate in available_switches
                            if candidate not in used_switches
                        ),
                        None,
                    )
                    if pick is not None:
                        used_switches.add(pick)
                        selected = f"switch {pick}"
                    else:
                        selected = choices[-1]
                else:
                    selected = choices[-1]
            else:
                selected = choices[0]
            fragments.append(selected)
    return _join_showdown_fragments(
        *fragments,
        preserve_pass=request_kind == "switch",
    )


def _advance_generation_battle(
    bridge: ShowdownBattleBridge,
    *,
    styles: tuple[str, str],
    callbacks: dict[str, object] | None = None,
) -> bool:
    request = bridge.request()
    summary = _request_summary(request)
    if summary.get("ended"):
        return False
    for side, style in (("p1", styles[0]), ("p2", styles[1])):
        side_req = _side_request(request, side)
        if not side_req or _side_request_kind(request, side) == "wait":
            continue
        callback = (callbacks or {}).get(side)
        if callback is not None:
            choice = callback(request)
        elif style == "max-damage":
            # Use the exact pinned simulator mechanics for source-state
            # generation.  This is deliberately separate from the registry
            # policy IDs used for labelled continuation arms.
            choice = _SimulatorMaxDamageContinuationPolicy(
                bridge,
                side=side,
            )(request)
        else:
            choice = _legal_policy_choice(request, side, style=style)
        if not choice or choice == "pass, pass":
            # A move request can briefly expose only stale/fainted active
            # entries while the simulator is resolving a terminal exchange.
            # There is no legal generation action in that transient state;
            # abandon this battle and start a fresh source battle instead of
            # manufacturing an illegal pass choice.
            return False
        accepted = bridge.choose(side, choice).get("accepted")
        if not accepted:
            # A stale force-switch request can change after the partner pick.
            # Treat it as an exhausted generation battle; collected fork rows
            # are already immutable and remain valid.
            return False
    current = bridge.request()
    return not bool(current["summary"].get("ended"))


def _collect_candidates_resilient(
    collector: StateForkCollector,
    candidates: list[CounterfactualCandidate],
    *,
    horizon: int,
    prng_seeds,
    collect_kwargs: dict,
) -> tuple[list, list[dict[str, object]]]:
    """Collect valid siblings even when one Showdown target is stale.

    Request-derived masks are authoritative, but a restored Showdown request
    can still reject an individual target fragment after a transient faint or
    replacement.  Retry each candidate independently so one malformed choice
    does not discard the rest of the source surface.  Only agent-action
    rejections are downgraded to diagnostics; continuation-policy rejections
    remain hard errors.
    """
    collected: list = []
    rejected: list[dict[str, object]] = []
    for candidate in candidates:
        try:
            collected.extend(
                collector.collect(
                    [candidate],
                    horizon=horizon,
                    prng_seeds=prng_seeds,
                    **collect_kwargs,
                )
            )
        except ValueError as exc:
            message = str(exc)
            if "Showdown rejected agent action" not in message:
                raise
            rejected.append(
                {
                    "candidate": candidate.to_dict(),
                    "error": message,
                    "horizon": int(horizon),
                    "future_seeds": list(prng_seeds),
                }
            )
    return collected, rejected


def _execute_pilot(args, spec: dict, out_dir: Path, spec_path: Path) -> dict:
    pin = SimulatorPin.from_file(args.pin.resolve())
    simulator_root = args.simulator_root.resolve()
    provenance = verify_simulator_pin(simulator_root, pin)
    registry = PolicyRegistry.from_file(
        args.policy_registry.resolve(),
        root=ROOT,
        require_files=True,
    )
    target_policy_id = str(args.target_policy_id or registry.target_policy_id)
    target_binding = registry.resolve(target_policy_id)
    if target_binding.kind not in {"bc", "ppo"}:
        raise SystemExit(
            f"target policy {target_policy_id!r} must be checkpoint-backed, got {target_binding.kind!r}"
        )
    typed_vocab = args.typed_vocab.resolve()
    feature_contract = build_feature_contract(typed_vocab_path=typed_vocab, mechanics_encoding=True)
    meta_db = MetaDatabase(live_fetch=False)
    p1_team = args.p1_team.resolve().read_text(encoding="utf-8")
    p2_team = args.p2_team.resolve().read_text(encoding="utf-8")
    team_orders = tuple(spec.get("team_orders") or ("1234", "1256", "1356", "3456"))
    opponent_styles = tuple(spec["opponent_policy_styles"])
    configured_opponent_ids = tuple(spec.get("opponent_policy_ids") or ())
    opponent_ids = configured_opponent_ids or tuple(
        f"builtin:legal-{style}-v1" for style in opponent_styles
    )
    if len(opponent_ids) != len(opponent_styles):
        raise SystemExit(
            "--opponent-policy-ids must contain the same number of IDs as "
            "--opponent-policies/--opponent-policy-styles"
        )
    try:
        agent_binding = registry.resolve(str(args.agent_policy_id))
        opponent_bindings = tuple(registry.resolve(policy_id) for policy_id in opponent_ids)
    except KeyError as exc:
        raise SystemExit(str(exc)) from exc
    unsupported = [
        binding.policy_id
        for binding in (agent_binding, *opponent_bindings)
        if binding.kind not in {"bc", "ppo", "heuristic", "random", "max_damage"}
    ]
    if unsupported:
        raise SystemExit(
            "the generated local driver does not have callbacks for policy kinds: "
            + ", ".join(unsupported)
        )
    if agent_binding.kind == "max_damage":
        raise SystemExit(
            "max-damage is supported as a simulator continuation stratum, "
            "but cannot define the candidate surface for the checkpoint target"
        )
    agent_adapter = registry.adapter(
        agent_binding.policy_id,
        device=args.policy_device,
        expected_contract=feature_contract,
    )
    opponent_adapters = tuple(
        registry.adapter(
            binding.policy_id,
            device=args.policy_device,
            expected_contract=feature_contract,
        )
        for binding in opponent_bindings
    )
    for binding in (agent_binding, *opponent_bindings):
        if args.agent_side not in binding.orientations:
            raise SystemExit(
                f"policy {binding.policy_id!r} does not support agent orientation {args.agent_side}"
            )
    generation_styles = tuple(spec["generation_policy_styles"])
    generation_policy_ids = tuple(
        str(value).strip()
        for value in spec.get("generation_policy_ids", [])
        if str(value).strip()
    )
    if generation_policy_ids and len(generation_policy_ids) != 2:
        raise SystemExit("generation_policy_ids must contain exactly two p1,p2 policy IDs")
    generation_bindings = tuple(
        registry.resolve(policy_id) for policy_id in generation_policy_ids
    ) if generation_policy_ids else ()
    generation_adapters = tuple(
        registry.adapter(
            binding.policy_id,
            device=args.policy_device,
            expected_contract=feature_contract,
        )
        for binding in generation_bindings
    )
    future_seeds = [
        [args.seed_base + index, 17 + index, 101 + index, 1001 + index]
        for index in range(args.future_seeds)
    ]
    adaptive_seeds = [
        [
            args.seed_base + 100_000 + index,
            17 + 100_000 + index,
            101 + 100_000 + index,
            1001 + 100_000 + index,
        ]
        for index in range(args.adaptive_future_seeds)
    ]
    sources: list[CounterfactualSource] = []
    samples = []
    source_counts: dict[str, int] = {}
    candidate_counts: list[int] = []
    selected_phase_counts: dict[str, int] = {name: 0 for name in _PHASE_NAMES}
    selected_strata_counts: dict[str, int] = {}
    unmet_quota_counts: dict[str, int] = {}
    requests_seen = 0
    censored_initial_rows = 0
    censored_extension_rows = 0
    extended_surface_count = 0
    candidate_rejections: list[dict[str, object]] = []
    state_index = 0
    battle_index = 0
    with ShowdownBattleBridge(simulator_root=simulator_root) as bridge:
        collector = StateForkCollector(
            ShowdownForkBackend(
                bridge,
                wall_clock_cap_s=None if args.no_wall_clock_cap else args.wall_clock_cap,
            ),
            simulator_commit=provenance["commit"],
            simulator_dist_sha256=provenance["dist_sha256"],
        )
        target_states = int(spec["states"])
        max_battles = args.battles if args.battles else None
        max_requests_per_battle = args.max_state_requests or max(
            32, int(args.states_per_battle) * 8
        )
        while state_index < target_states and (
            max_battles is None or battle_index < max_battles
        ):
            battle_id = f"{str(args.battle_id_prefix).strip()}_{battle_index:03d}"
            battle_seed = [args.seed_base + battle_index, 200 + battle_index, 400 + battle_index, 800 + battle_index]
            bridge.create(
                {
                    "formatid": pin.format_id,
                    "seed": battle_seed,
                    "p1": {"name": "PilotAgent", "team": p1_team},
                    "p2": {"name": "PilotOpponent", "team": p2_team},
                }
            )
            order = team_orders[battle_index % len(team_orders)]
            if not bridge.choose("p1", f"team {order}").get("accepted"):
                raise RuntimeError(f"Showdown rejected p1 team preview choice team {order}")
            if not bridge.choose("p2", f"team {order}").get("accepted"):
                raise RuntimeError(f"Showdown rejected p2 team preview choice team {order}")
            history: list[np.ndarray] = []
            generation_callbacks: dict[str, object] = {}
            if generation_bindings:
                for side, binding, adapter, style in zip(
                    ("p1", "p2"), generation_bindings, generation_adapters, generation_styles
                ):
                    if binding.kind == "max_damage":
                        generation_callbacks[side] = _SimulatorMaxDamageContinuationPolicy(
                            bridge, side=side
                        )
                    elif adapter is not None:
                        generation_callbacks[side] = _CheckpointContinuationPolicy(
                            bridge,
                            side=side,
                            battle_id=battle_id,
                            adapter=adapter,
                            typed_vocab=typed_vocab,
                            feature_contract=feature_contract,
                            meta_db=meta_db,
                            fallback_style=style,
                        )
            state_in_battle = 0
            requests_in_battle = 0
            phase_counts: dict[str, int] = {name: 0 for name in _PHASE_NAMES}
            strata_counts: dict[str, int] = {}
            quota_strata_counts: dict[str, int] = {
                key: 0 for key in dict(spec.get("strata_quotas") or {})
            }
            while (
                state_index < target_states
                and requests_in_battle < max_requests_per_battle
                and (not args.battles or state_in_battle < args.states_per_battle)
            ):
                request = bridge.request()
                requests_in_battle += 1
                requests_seen += 1
                if _request_summary(request).get("ended"):
                    break
                request_state = _side_request_kind(request, args.agent_side)
                if request_state == "wait":
                    # The other side may be in a forced replacement or a
                    # mid-turn pivot while this agent has no actionable
                    # request.  Advance that side's legal generation choice
                    # rather than discarding the battle; once it resolves,
                    # the agent can provide the next source observation.
                    if not _advance_generation_battle(
                        bridge, styles=generation_styles, callbacks=generation_callbacks
                    ):
                        break
                    continue
                if request_state not in {"move", "switch"}:
                    break
                source, view, mask0, mask1, _request = _view_and_source(
                    bridge,
                    battle_id=battle_id,
                    state_index=state_in_battle,
                    history=history,
                    typed_vocab=typed_vocab,
                    feature_contract=feature_contract,
                    meta_db=meta_db,
                    agent_side=args.agent_side,
                )
                source_dict = source.to_dict()
                source_strata = set(snapshot_strata(source_dict))
                phase = _source_phase(source)
                should_capture, unmet = _should_capture_source(
                    source,
                    phase=phase,
                    strata=source_strata,
                    selected_count=state_in_battle,
                    target_count=args.states_per_battle if args.battles else target_states,
                    phase_counts=phase_counts,
                    strata_counts=quota_strata_counts,
                    phase_quotas=dict(spec.get("phase_quotas") or {}),
                    strata_quotas=dict(spec.get("strata_quotas") or {}),
                )
                if not should_capture:
                    for key in unmet:
                        unmet_quota_counts[key] = unmet_quota_counts.get(key, 0) + 1
                    if args.verbose:
                        print(
                            f"[pilot] deferring {source.source_state_id}: phase={phase} "
                            f"strata={sorted(source_strata)} unmet={unmet}",
                            flush=True,
                        )
                    if not _advance_generation_battle(
                        bridge, styles=generation_styles, callbacks=generation_callbacks
                    ):
                        break
                    continue
                try:
                    candidates = _candidate_records(
                        request,
                        view,
                        mask0,
                        mask1,
                        count=args.actions,
                        force_switch=any(_effective_force_switch_flags(request, args.agent_side)),
                        side=args.agent_side,
                        policy_adapter=agent_adapter,
                        policy_tokens=source.tokens,
                    )
                except RuntimeError as exc:
                    # A request with no legal joint candidate can occur during
                    # a transient simulator resolution.  Advance it without
                    # emitting a malformed source row.  Smaller legal
                    # surfaces are retained by _candidate_records.
                    if args.verbose:
                        print(f"[pilot] skipping {source.source_state_id}: {exc}", flush=True)
                    if not _advance_generation_battle(
                        bridge, styles=generation_styles, callbacks=generation_callbacks
                    ):
                        break
                    continue
                if args.verbose:
                    print(
                        json.dumps(
                            {
                                "source_state_id": source.source_state_id,
                                "request_state": request_state,
                                "request_summary": request.get("summary"),
                                "agent_request": _request_state_for_side(request, args.agent_side),
                                "agent_masks": {
                                    "slot0": np.flatnonzero(mask0).tolist(),
                                    "slot1": np.flatnonzero(mask1).tolist(),
                                },
                                "candidates": [candidate.to_dict() for candidate in candidates],
                            },
                            indent=2,
                        ),
                        flush=True,
                    )
                sources.append(source)
                selected_phase_counts[phase] = selected_phase_counts.get(phase, 0) + 1
                phase_counts[phase] = phase_counts.get(phase, 0) + 1
                for label in source_strata:
                    selected_strata_counts[label] = selected_strata_counts.get(label, 0) + 1
                    strata_counts[label] = strata_counts.get(label, 0) + 1
                for quota_name in quota_strata_counts:
                    if _quota_matches(quota_name, phase=phase, strata=source_strata):
                        quota_strata_counts[quota_name] += 1
                source_counts[request_state] = source_counts.get(request_state, 0) + 1
                candidate_counts.append(len(candidates))
                for opponent_index, (style, opponent_id, opponent_binding) in enumerate(
                    zip(opponent_styles, opponent_ids, opponent_bindings)
                ):
                    policy_context = build_policy_context(
                        agent=agent_binding,
                        opponent=opponent_binding,
                        agent_side=args.agent_side,
                        agent_team=args.p1_team if args.agent_side == "p1" else args.p2_team,
                        opponent_team=args.p2_team if args.agent_side == "p1" else args.p1_team,
                    )
                    opponent_adapter = opponent_adapters[opponent_index]
                    opponent_side = "p2" if args.agent_side == "p1" else "p1"
                    continuation_agent = (
                        _CheckpointContinuationPolicy(
                            bridge,
                            side=args.agent_side,
                            battle_id=battle_id,
                            adapter=agent_adapter,
                            typed_vocab=typed_vocab,
                            feature_contract=feature_contract,
                            meta_db=meta_db,
                            fallback_style=str(args.agent_policy_style).casefold(),
                        )
                        if agent_adapter is not None
                        else lambda req: _legal_policy_choice(
                            req,
                            args.agent_side,
                            style=str(args.agent_policy_style).casefold(),
                        )
                    )
                    continuation_opponent = (
                        _SimulatorMaxDamageContinuationPolicy(
                            bridge,
                            side=opponent_side,
                        )
                        if opponent_binding.kind == "max_damage"
                        else _CheckpointContinuationPolicy(
                            bridge,
                            side=opponent_side,
                            battle_id=battle_id,
                            adapter=opponent_adapter,
                            typed_vocab=typed_vocab,
                            feature_contract=feature_contract,
                            meta_db=meta_db,
                            fallback_style=style,
                        )
                        if opponent_adapter is not None
                        else lambda req, style=style, opponent_side=opponent_side: _legal_policy_choice(
                            req,
                            opponent_side,
                            style=style,
                        )
                    )
                    collect_kwargs = {
                        "agent_side": args.agent_side,
                        "opponent_policy_id": opponent_id,
                        "opponent_checkpoint": (
                            str(opponent_binding.checkpoint)
                            if opponent_binding.checkpoint is not None
                            else None
                        ),
                        "opponent_policy": continuation_opponent,
                        "agent_policy": continuation_agent,
                        "source_state_id": source.source_state_id,
                        "source": source,
                        "strict_candidates": True,
                        "wall_clock_cap_s": (
                            None if args.no_wall_clock_cap else args.wall_clock_cap
                        ),
                        "agent_policy_id": agent_binding.policy_id,
                        "agent_checkpoint": (
                            str(agent_binding.checkpoint)
                            if agent_binding.checkpoint is not None
                            else args.agent_checkpoint
                        ),
                        "policy_context": policy_context,
                    }
                    initial_samples, rejected = _collect_candidates_resilient(
                        collector,
                        candidates,
                        horizon=args.horizon,
                        prng_seeds=future_seeds,
                        collect_kwargs=collect_kwargs,
                    )
                    candidate_rejections.extend(rejected)
                    samples.extend(initial_samples)
                    censored_initial_rows += sum(
                        bool(item.censored or not item.terminal or item.return_value is None)
                        for item in initial_samples
                    )
                    # A short-horizon censored result is not silently turned
                    # into zero.  Re-run the complete source/opponent surface
                    # at the extended horizon with the same common-random
                    # seed vectors so action comparisons remain paired.
                    if (
                        args.censored_horizon
                        and any(item.censored for item in initial_samples)
                    ):
                        extended_samples, rejected = _collect_candidates_resilient(
                            collector,
                            candidates,
                            horizon=args.censored_horizon,
                            prng_seeds=future_seeds,
                            collect_kwargs=collect_kwargs,
                        )
                        candidate_rejections.extend(rejected)
                        samples.extend(extended_samples)
                        extended_surface_count += 1
                        censored_extension_rows += sum(
                            bool(item.censored or not item.terminal or item.return_value is None)
                            for item in extended_samples
                        )
                    # Common-random seeds are normally sufficient.  When all
                    # currently observed action means are effectively tied,
                    # spend the optional extra seeds only on that source's
                    # candidate surface instead of multiplying every rollout.
                    if adaptive_seeds:
                        by_action: dict[tuple[int, int], list[float]] = {}
                        for item in initial_samples:
                            if item.candidate is None or item.return_value is None or item.censored:
                                continue
                            by_action.setdefault(item.candidate.action_pair, []).append(
                                float(item.return_value)
                            )
                        means = [sum(values) / len(values) for values in by_action.values() if values]
                        if len(means) >= 2 and max(means) - min(means) <= args.tie_tolerance:
                            tied_actions = [
                                candidate
                                for candidate in candidates
                                if candidate.action_pair in by_action
                            ]
                            if tied_actions:
                                adaptive_kwargs = {
                                    "agent_side": args.agent_side,
                                    "opponent_policy_id": opponent_id,
                                    "opponent_checkpoint": (
                                        str(opponent_binding.checkpoint)
                                        if opponent_binding.checkpoint is not None
                                        else None
                                    ),
                                    "opponent_policy": continuation_opponent,
                                    "agent_policy": continuation_agent,
                                    "source_state_id": source.source_state_id,
                                    "source": source,
                                    "strict_candidates": True,
                                    "wall_clock_cap_s": None if args.no_wall_clock_cap else args.wall_clock_cap,
                                    "agent_policy_id": agent_binding.policy_id,
                                    "agent_checkpoint": (
                                        str(agent_binding.checkpoint)
                                        if agent_binding.checkpoint is not None
                                        else args.agent_checkpoint
                                    ),
                                    "policy_context": policy_context,
                                }
                                adaptive_samples, rejected = _collect_candidates_resilient(
                                    collector,
                                    tied_actions,
                                    horizon=args.horizon,
                                    prng_seeds=adaptive_seeds,
                                    collect_kwargs=adaptive_kwargs,
                                )
                                candidate_rejections.extend(rejected)
                                samples.extend(adaptive_samples)
                state_index += 1
                state_in_battle += 1
                if not _advance_generation_battle(
                    bridge, styles=generation_styles, callbacks=generation_callbacks
                ):
                    break
            battle_index += 1
    sources_path = out_dir / "pilot_sources.jsonl"
    forks_path = out_dir / "pilot_forks.jsonl"
    sources_path.parent.mkdir(parents=True, exist_ok=True)
    with sources_path.open("w", encoding="utf-8") as handle:
        for source in sources:
            handle.write(json.dumps(source.to_dict(), ensure_ascii=False) + "\n")
    rows_written = write_jsonl(forks_path, samples)
    terminal_rows = sum(bool(row.terminal and not row.censored and row.return_value is not None) for row in samples)
    source_by_hash = {source.source_state_hash: source for source in sources}

    def _censor_bucket_stats(
        buckets: dict[str, list[int]],
    ) -> dict[str, dict[str, float | int]]:
        return {
            key: {
                "rows": len(values),
                "censored": int(sum(values)),
                "censor_rate": float(sum(values) / len(values)) if values else 0.0,
            }
            for key, values in sorted(buckets.items())
        }

    censor_by_action: dict[str, list[int]] = {}
    censor_by_opponent: dict[str, list[int]] = {}
    censor_by_stratum: dict[str, list[int]] = {}
    effective_groups: dict[tuple[str, str, str], list[int]] = {}
    for item in samples:
        censored = int(bool(item.censored or not item.terminal or item.return_value is None))
        action_key = (
            ":".join(str(value) for value in item.candidate.action_pair)
            if item.candidate is not None
            else str(item.action)
        )
        censor_by_action.setdefault(action_key, []).append(censored)
        censor_by_opponent.setdefault(str(item.opponent_policy_id), []).append(censored)
        source = source_by_hash.get(item.source_state_hash)
        strata = snapshot_strata(source.to_dict()) if source is not None else {"unknown"}
        for label in strata or {"unknown"}:
            censor_by_stratum.setdefault(str(label), []).append(censored)
        effective_key = (
            str(item.source_state_hash),
            str(item.opponent_policy_id),
            action_key,
        )
        effective_groups.setdefault(effective_key, []).append(censored)
    effective_censored_groups = [
        flags for flags in effective_groups.values() if all(flags)
    ]
    effective_censor_rate = (
        float(len(effective_censored_groups) / len(effective_groups))
        if effective_groups
        else 0.0
    )
    report = {
        **spec,
        "execution": "completed",
        "source_mode": "local_showdown_generated",
        "source_mode_note": (
            "Sources are generated from the pinned local simulator using the supplied teams "
            "and registry-bound callbacks; they are not replay/live battle states."
        ),
        "spec": str(spec_path),
        "simulator": provenance,
        "typed_vocab": str(typed_vocab),
        "typed_vocab_sha256": vocab_fingerprint(typed_vocab),
        "feature_contract": feature_contract,
        "source_artifacts": str(sources_path),
        "fork_artifact": str(forks_path),
        "states_written": len(sources),
        "requested_battles": args.battles or None,
        "states_per_battle": args.states_per_battle if args.battles else None,
        "battles_attempted": battle_index,
        "source_battles": len({source.battle_id for source in sources}),
        "agent_side": args.agent_side,
        "opponent_side": "p2" if args.agent_side == "p1" else "p1",
        "rows_written": rows_written,
        "terminal_rows": terminal_rows,
        "censored_rows": rows_written - terminal_rows,
        "censored_rows_initial_horizon": censored_initial_rows,
        "censored_rows_after_extension": censored_extension_rows,
        "extended_surfaces": extended_surface_count,
        "censoring_by_action": _censor_bucket_stats(censor_by_action),
        "censoring_by_opponent_policy": _censor_bucket_stats(censor_by_opponent),
        "censoring_by_stratum": _censor_bucket_stats(censor_by_stratum),
        "effective_action_group_censoring": {
            "groups": len(effective_groups),
            "censored_groups": len(effective_censored_groups),
            "censor_rate": effective_censor_rate,
            "definition": "a group is censored only when no row at any attempted horizon has a terminal return",
        },
        "request_state_counts": source_counts,
        "requests_seen": requests_seen,
        "selected_phase_counts": selected_phase_counts,
        "selected_strata_counts": selected_strata_counts,
        "unmet_quota_observations": unmet_quota_counts,
        "phase_quotas": dict(spec.get("phase_quotas") or {}),
        "strata_quotas": dict(spec.get("strata_quotas") or {}),
        "max_state_requests_per_battle": max_requests_per_battle,
        "forced_switch_sources": sum(any(source.force_switch) for source in sources),
        "candidate_count_min": min(candidate_counts) if candidate_counts else 0,
        "candidate_count_max": max(candidate_counts) if candidate_counts else 0,
        "candidate_count_mean": (
            float(sum(candidate_counts) / len(candidate_counts))
            if candidate_counts
            else 0.0
        ),
        "candidate_rejection_count": len(candidate_rejections),
        "candidate_rejections": candidate_rejections,
        "candidate_policy_effective": (
            "checkpoint_registry_top_k_for_ordinary_all_legal_forced_switch"
            if agent_adapter is not None
            else "bounded_evenly_spaced_ordinary_all_legal_forced_switch"
        ),
        "opponent_policy_ids": list(opponent_ids),
        "agent_policy_id": agent_binding.policy_id,
        "policy_registry": str(registry.source_path) if registry.source_path else None,
        "policy_registry_sha256": registry.registry_sha256,
        "target_policy_id": target_policy_id,
        "target_policy": target_binding.to_dict(),
        "agent_policy": agent_binding.to_dict(),
        "opponent_policies": [binding.to_dict() for binding in opponent_bindings],
        "policy_label_status": (
            "checkpoint_and_simulator_native_callbacks_enabled"
            if agent_adapter is not None
            and all(
                adapter is not None or binding.kind == "max_damage"
                for adapter, binding in zip(opponent_adapters, opponent_bindings)
            )
            else "checkpoint_callbacks_enabled_for_effective_bindings"
            if agent_adapter is not None or any(opponent_adapters)
            else "heuristic_canary_callbacks_target_frozen_but_not_executed"
        ),
        "policy_label_gaps": [
            *([] if agent_adapter is not None else [
                "effective_agent_policy_is_builtin_heuristic_not_frozen_target",
            ]),
            *([] if all(
                adapter is not None or binding.kind == "max_damage"
                for adapter, binding in zip(opponent_adapters, opponent_bindings)
            ) else [
                "one_or_more_opponent_policies_are_builtin_heuristics",
            ]),
            *([] if any(binding.kind == "max_damage" for binding in opponent_bindings) else [
                "actual_max_damage_policy_not_used",
            ]),
        ],
        "opponent_policy_styles": list(opponent_styles),
        "generation_policy_styles": list(generation_styles),
        "agent_policy_style": str(args.agent_policy_style).casefold(),
        "common_future_seeds": future_seeds,
        "planned_rollouts": spec["planned_rollouts"],
        "max_expected_rollouts": None,
        "rollout_count_is_variable": True,
        "status": "completed"
        if len(sources) == int(spec["states"]) and rows_written > 0
        else "incomplete",
    }
    report_path = out_dir / "pilot_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["report"] = str(report_path)
    return report


if __name__ == "__main__":
    main()
