#!/usr/bin/env python3
"""Audit exact policy behavior contracts across BC, PPO, eval, and CV deploy."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from gymnasium.spaces import Box, MultiDiscrete

from config.settings import (
    BATTLE_FORMAT,
    BC_MODEL_PATH,
    DEX_CACHE_PATH,
    PIKALYTICS_META_PATH,
    path_matches_current_regulation,
)
from scripts.compare_saved_live_policies import _load_contexts, _predict
from src.core.data.state_tokenizer import N_FIELDS, STACKED_N_TOKENS
from src.core.model.transformer_bot import load_model
from src.cv_bridge.bc_policy import BCPolicy, PPOPolicy
from src.doubles.data.action_space_spec import ACTION_SIZE
from src.doubles.rl.custom_policy import VGCBehaviorMaskablePolicy
from src.doubles.rl.ppo_compat import load_maskable_ppo
from src.doubles.teams.team_pool import candidate_team_path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _showdown_species(path: Path) -> list[str]:
    from poke_env.data import to_id_str

    species: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line[:1].isspace() or line.startswith(("-", "Ability:", "Level:", "Tera Type:", "EVs:", "IVs:")):
            continue
        if " @ " in line:
            name = line.split(" @ ", 1)[0].strip()
            if " (" in name:
                name = name.split(" (", 1)[0]
            species.append(to_id_str(name))
    return species


def _live_species(path: Path) -> list[str]:
    from poke_env.data import to_id_str

    payload = json.loads(path.read_text(encoding="utf-8"))
    return [to_id_str(row["species"]) for row in payload.get("pokemon", [])]


def _pairs(values: np.ndarray) -> list[tuple[int, int]]:
    return [tuple(map(int, row)) for row in np.asarray(values).reshape(-1, 2)]


def _saved_inputs(root: Path) -> tuple[list[dict], np.ndarray, np.ndarray, dict]:
    contexts, ingestion = _load_contexts(root)
    if not contexts:
        raise ValueError(f"No exact model inputs found below {root}")
    observations = np.stack(
        [np.asarray(row["report"]["model_input"]["token_ids"]) for row in contexts]
    ).astype(np.float32)
    masks = np.stack(
        [
            np.concatenate(
                [
                    np.asarray(row["report"]["model_input"]["slot_a_mask"], dtype=bool),
                    np.asarray(row["report"]["model_input"]["slot_b_mask"], dtype=bool),
                ]
            )
            for row in contexts
        ]
    )
    return contexts, observations, masks, ingestion


def _reference_bc_predictions(
    checkpoint: Path,
    contexts: list[dict],
    observations: np.ndarray,
    *,
    device: str,
    batch_size: int,
) -> list[tuple[int, int]]:
    model = load_model(checkpoint, device=device)
    predictions: list[tuple[int, int]] = []
    for start in range(0, len(contexts), batch_size):
        batch_contexts = contexts[start : start + batch_size]
        tokens = torch.as_tensor(
            observations[start : start + batch_size], dtype=torch.long, device=device
        )
        predictions.extend(_predict(model, tokens, batch_contexts))
    return predictions


def _bc_live_predictions(
    checkpoint: Path,
    contexts: list[dict],
    observations: np.ndarray,
    *,
    device: str,
) -> tuple[BCPolicy, list[tuple[int, int]]]:
    policy = BCPolicy(checkpoint, device=device)
    out: list[tuple[int, int]] = []
    for context, obs in zip(contexts, observations, strict=True):
        model_input = context["report"]["model_input"]
        masks = {
            "slot_a": np.asarray(model_input["slot_a_mask"], dtype=bool),
            "slot_b": np.asarray(model_input["slot_b_mask"], dtype=bool),
        }
        roster = list((context.get("report") or {}).get("roster") or [])
        action = policy(obs, masks, roster_species=roster)
        if not isinstance(action, tuple):
            raise ValueError("Doubles BC policy returned a singles action")
        out.append(tuple(map(int, action)))
    return policy, out


def _fresh_ppo_seed_predictions(
    checkpoint: Path,
    observations: np.ndarray,
    masks: np.ndarray,
    *,
    device: str,
) -> list[tuple[int, int]]:
    policy = VGCBehaviorMaskablePolicy(
        Box(
            low=-np.inf,
            high=np.inf,
            shape=(STACKED_N_TOKENS, N_FIELDS),
            dtype=np.float32,
        ),
        MultiDiscrete([ACTION_SIZE, ACTION_SIZE]),
        lr_schedule=lambda _: 5e-6,
        bc_model_path=checkpoint,
    ).to(device)
    actions, _ = policy.predict(
        observations,
        deterministic=True,
        action_masks=masks,
    )
    return _pairs(actions)


def _trained_ppo_parity(
    checkpoint: Path,
    contexts: list[dict],
    observations: np.ndarray,
    masks: np.ndarray,
    *,
    device: str,
) -> dict:
    # Use the same compatibility loader as Champions deployment and league
    # evaluation.  Historical PPO checkpoints predate the temporal position
    # embeddings and carry an optimizer with an older parameter-group shape;
    # raw SB3 loading can fail before parity is measured.
    direct = load_maskable_ppo(checkpoint, device=device)
    expected, _ = direct.predict(
        observations, deterministic=True, action_masks=masks
    )
    expected_pairs = _pairs(expected)
    live = PPOPolicy(checkpoint, device=device)
    actual: list[tuple[int, int]] = []
    for context, obs in zip(contexts, observations, strict=True):
        model_input = context["report"]["model_input"]
        actual.append(
            live(
                obs,
                {
                    "slot_a": np.asarray(model_input["slot_a_mask"], dtype=bool),
                    "slot_b": np.asarray(model_input["slot_b_mask"], dtype=bool),
                },
            )
        )
    matches = sum(a == b for a, b in zip(expected_pairs, actual, strict=True))
    return {
        "checkpoint": str(checkpoint.resolve()),
        "contract": live.contract_metadata(),
        "decisions": len(actual),
        "matches": matches,
        "mismatches": len(actual) - matches,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bc-model",
        type=Path,
        default=Path("models/experiments/bc_reg_mb_policy_v2b_w1_5.pt"),
    )
    parser.add_argument("--live-root", type=Path, default=Path("logs/deploy"))
    parser.add_argument("--ppo-model", type=Path)
    parser.add_argument(
        "--league-team",
        type=Path,
        help="League learner team; defaults to PPO metadata, then legacy TEAM_PATH",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("logs/eval/pipeline_alignment/latest.json"),
    )
    args = parser.parse_args()

    bc_model = args.bc_model.resolve()
    league_team = candidate_team_path(
        args.ppo_model.resolve() if args.ppo_model is not None else Path("candidate.zip"),
        args.league_team,
    ).resolve()
    if not league_team.is_file():
        raise FileNotFoundError(f"League team not found: {league_team}")
    live_root = args.live_root.resolve()
    contexts, observations, masks, ingestion = _saved_inputs(live_root)
    reference = _reference_bc_predictions(
        bc_model,
        contexts,
        observations,
        device=args.device,
        batch_size=args.batch_size,
    )
    live_policy, live_predictions = _bc_live_predictions(
        bc_model, contexts, observations, device=args.device
    )
    seed_predictions = _fresh_ppo_seed_predictions(
        bc_model, observations, masks, device=args.device
    )
    live_matches = sum(a == b for a, b in zip(reference, live_predictions, strict=True))
    seed_matches = sum(a == b for a, b in zip(reference, seed_predictions, strict=True))
    production_model = load_model(BC_MODEL_PATH, device="cpu")

    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "authoritative_regulation": {
            "battle_format": BATTLE_FORMAT,
            "team": str(league_team),
            "dex": str(DEX_CACHE_PATH.resolve()),
            "meta": str(PIKALYTICS_META_PATH.resolve()),
            "current_regulation_consistent": all(
                path_matches_current_regulation(path)
                for path in (BATTLE_FORMAT, DEX_CACHE_PATH, PIKALYTICS_META_PATH)
            ),
        },
        "tensor_action_contract": {
            "observation_shape": [STACKED_N_TOKENS, N_FIELDS],
            "action_shape": [ACTION_SIZE, ACTION_SIZE],
        },
        "checkpoint_roles": {
            "production_bc": {
                "path": str(BC_MODEL_PATH.resolve()),
                "sha256": _sha256(BC_MODEL_PATH),
                "slot1_conditioned": bool(production_model.config.slot1_conditioned),
            },
            "league_seed_bc": {
                "path": str(bc_model),
                "sha256": _sha256(bc_model),
                "slot1_conditioned": bool(live_policy.model.config.slot1_conditioned),
            },
            "same_checkpoint": _sha256(BC_MODEL_PATH) == _sha256(bc_model),
            "status": (
                "aligned"
                if _sha256(BC_MODEL_PATH) == _sha256(bc_model)
                else "intentional_unpromoted_research_checkpoint"
            ),
        },
        "team_distribution_alignment": {
            "league_team": str(league_team),
            "league_species": _showdown_species(league_team),
            "live_team": str(Path("teams/champions_live_team.json").resolve()),
            "live_species": _live_species(Path("teams/champions_live_team.json")),
            "same_species_roster": (
                _showdown_species(league_team)
                == _live_species(Path("teams/champions_live_team.json"))
            ),
            "status": (
                "aligned"
                if _showdown_species(league_team)
                == _live_species(Path("teams/champions_live_team.json"))
                else "research_team_differs_from_live_deployment_team"
            ),
        },
        "saved_live_contexts": {
            "root": str(live_root),
            "ingestion": ingestion,
            "exact_decisions": len(contexts),
            "ordinary_turns": sum(
                not bool(row["report"].get("force_switch")) for row in contexts
            ),
            "force_switch_decisions": sum(
                bool(row["report"].get("force_switch")) for row in contexts
            ),
        },
        "bc_eval_vs_cv_deploy": {
            "contract": live_policy.contract_metadata(),
            "matches": live_matches,
            "mismatches": len(contexts) - live_matches,
        },
        "bc_vs_fresh_ppo_seed": {
            "decoder": "normalized_autoregressive_joint_map",
            "matches": seed_matches,
            "mismatches": len(contexts) - seed_matches,
        },
        "intentional_mode_differences": [
            "PPO rollouts sample stochastically; validation/promotion/deployment use deterministic joint MAP.",
            "League battle-policy training defaults to model-independent coverage preview; live deployment uses the preview model.",
            "Production BC and the V2b league seed remain distinct checkpoints until the V2b promotion gate is approved.",
        ],
    }
    if args.ppo_model is not None:
        report["ppo_eval_vs_cv_deploy"] = _trained_ppo_parity(
            args.ppo_model.resolve(),
            contexts,
            observations,
            masks,
            device=args.device,
        )

    action_contract_failures = (len(contexts) - live_matches) + (
        len(contexts) - seed_matches
    )
    if args.ppo_model is not None:
        action_contract_failures += int(report["ppo_eval_vs_cv_deploy"]["mismatches"])
    team_aligned = bool(report["team_distribution_alignment"]["same_species_roster"])
    has_ppo_candidate = args.ppo_model is not None
    blockers: list[str] = []
    if not team_aligned:
        blockers.append(
            "League self-play optimizes a different fixed roster than Champions live deployment."
        )
    if not has_ppo_candidate:
        blockers.append("No trained PPO candidate was supplied for deployment parity.")
    report["overall"] = {
        "action_behavior_alignment_pass": action_contract_failures == 0,
        "deployment_team_distribution_aligned": team_aligned,
        "pipeline_ready_for_live_targeted_training": (
            action_contract_failures == 0 and team_aligned
        ),
        "behavior_contract_ready_for_promotion_evaluation": (
            action_contract_failures == 0 and team_aligned and has_ppo_candidate
        ),
        "ready_for_live_promotion": False,
        "promotion_note": "Strength gates and bounded live shadow validation are separate requirements.",
        "blocking_findings": blockers,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Report: {args.out.resolve()}")

    if action_contract_failures or not report["authoritative_regulation"]["current_regulation_consistent"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
