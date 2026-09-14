#!/usr/bin/env python3
"""Audit p1/p2 invariants on self-contained counterfactual snapshots.

This is an offline structural audit.  It restores each selected source in the
pinned Showdown build, creates a side-swapped snapshot, and compares the
corresponding first-person packets.  It does not run a battle rollout and it
does not alter any training, reranking, or live-play artifact.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate_counterfactual_ranking import _q_scores  # noqa: E402
from scripts.run_counterfactual_pilot import (  # noqa: E402
    _request_action_masks,
    _view_and_source,
)
from scripts.train_transition_value import _TransitionValueHeads  # noqa: E402
from src.core.data.typed_vocab import load_typed_vocab, vocab_fingerprint  # noqa: E402
from src.core.model.transformer_bot import load_model  # noqa: E402
from src.core.training.data_contract import (  # noqa: E402
    assert_contract_compatible,
    build_feature_contract,
)
from src.doubles.data.semantic_action import semantic_candidate_feature_tensors  # noqa: E402
from src.doubles.rl.state_fork_collector import (  # noqa: E402
    CounterfactualSource,
    ShowdownBattleBridge,
    SimulatorPin,
    assert_artifact_simulator_pin,
    load_jsonl,
    stable_state_hash,
)
from src.doubles.rl.symmetry import (  # noqa: E402
    mirror_snapshot,
    mirror_reward,
    mirror_terminal_status,
    swap_side_identifier,
)
from src.doubles.planning.meta_database import MetaDatabase  # noqa: E402


_STATE_INDEX_RE = re.compile(r"(?:^|:)state_(\d+)$")


def _opposite(side: str) -> str:
    return "p2" if side == "p1" else "p1"


def _source_map(samples: list) -> OrderedDict[str, CounterfactualSource]:
    result: OrderedDict[str, CounterfactualSource] = OrderedDict()
    for sample in samples:
        if sample.source is not None:
            result.setdefault(sample.source_state_hash, sample.source)
    return result


def _state_index(source: CounterfactualSource) -> int:
    match = _STATE_INDEX_RE.search(str(source.source_state_id or ""))
    return int(match.group(1)) if match else 0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _current_frame(tokens: Any) -> np.ndarray:
    frame = np.asarray(tokens, dtype=np.int64)
    if frame.ndim == 3:
        frame = frame[-1]
    if frame.ndim == 2 and frame.shape[0] >= 13:
        return frame[-13:]
    raise ValueError(f"expected stacked (39,25) or frame (13,25), got {frame.shape}")


def _packet(source: CounterfactualSource) -> dict[str, Any]:
    return {
        "tokens": _current_frame(source.tokens).tolist(),
        "mask_slot0": list(source.mask_slot0 or []),
        "mask_slot1": list(source.mask_slot1 or []),
        "roster_species": list(source.roster_species),
        "request_type": source.request_type,
        "force_switch": list(source.force_switch or []),
    }


def _summary_by_side(request: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    return {
        str(item.get("id")): item
        for item in request.get("summary", {}).get("sides", [])
        if item and item.get("id")
    }


def _summary_swap_ok(original: Mapping[str, Any], mirrored: Mapping[str, Any]) -> bool:
    left = _summary_by_side(original)
    right = _summary_by_side(mirrored)
    if set(right) != set(left):
        return False
    for side, row in left.items():
        counterpart = right.get(_opposite(side))
        if counterpart is None:
            return False
        for field in ("name", "pokemonLeft", "totalHp", "totalMaxHp"):
            if counterpart.get(field) != row.get(field):
                return False
        if counterpart.get("active") != row.get("active"):
            return False
    return True


def _features(tokens: Any, roster: list[str], typed_vocab: Path) -> tuple[np.ndarray, ...]:
    values = []
    for actor_slot in (0, 1):
        values.append(
            semantic_candidate_feature_tensors(
                np.asarray(tokens, dtype=np.int64),
                actor_slot=actor_slot,
                vocab_path=typed_vocab,
                roster_species=roster,
            )
        )
    return tuple(values)


def _reward_status_ok(status: str | None, value: float | None, *, tolerance: float = 1e-6) -> bool:
    """Check the stored first-person terminal label before mirroring it.

    A side swap must turn a win into a loss and negate its zero-sum return.  A
    previous version only compared a value with itself, which counted rows but
    could not detect a status/return mismatch.
    """
    if value is None or status is None:
        return True
    expected = {"win": 1.0, "loss": -1.0, "tie": 0.0}.get(str(status))
    if expected is None:
        return False
    mirrored_status = mirror_terminal_status(status)
    mirrored_value = mirror_reward(float(value))
    mirrored_expected = {"win": 1.0, "loss": -1.0, "tie": 0.0}.get(str(mirrored_status))
    return (
        mirrored_expected is not None
        and abs(float(value) - expected) <= tolerance
        and mirrored_value is not None
        and abs(float(mirrored_value) - mirrored_expected) <= tolerance
    )


def _q_context(args: argparse.Namespace, expected_contract: Mapping[str, Any] | None):
    if args.heads is None:
        return None
    payload = torch.load(args.heads, map_location=args.device, weights_only=False)
    model_path = args.model or Path(str(payload.get("source_model", "")))
    if not model_path or not model_path.is_file():
        raise SystemExit("--model is required when --heads does not record a valid source_model")
    model = load_model(model_path, device=args.device, expected_contract=expected_contract)
    if payload.get("model_state_dict") is not None:
        model.load_state_dict(payload["model_state_dict"], strict=True)
    tables = load_typed_vocab(str(args.typed_vocab))
    heads = _TransitionValueHeads(
        model.config.d_model,
        model.config.action_size,
        species_vocab_size=max(tables.get("species", {}).values(), default=0) + 1,
        move_vocab_size=max(tables.get("move", {}).values(), default=0) + 1,
    ).to(args.device)
    heads.load_state_dict(payload["heads"], strict=True)
    model.eval()
    heads.eval()
    return model, heads


def _score_actions(model, heads, packet: CounterfactualSource, rows: list, typed_vocab: Path, device: str) -> dict[str, float]:
    tokens = torch.as_tensor(packet.tokens, dtype=torch.long, device=device)
    if tokens.ndim == 2:
        tokens = tokens.unsqueeze(0)
    with torch.no_grad():
        pooled = model.encode_state(tokens)
    if pooled.shape[0] != 1:
        pooled = pooled[-1:]
    roster = list(packet.roster_species)
    f0, f1, s0, m0, s1, m1, pairs = [], [], [], [], [], [], []
    for row in rows:
        candidate = row.candidate
        if candidate is None:
            continue
        c0 = semantic_candidate_feature_tensors(
            np.asarray(packet.tokens), actor_slot=0, vocab_path=typed_vocab,
            roster_species=roster,
        )
        c1 = semantic_candidate_feature_tensors(
            np.asarray(packet.tokens), actor_slot=1, vocab_path=typed_vocab,
            roster_species=roster,
        )
        # The candidate matrix is deterministic; indexing it avoids rebuilding
        # semantic objects with subtly different roster context.
        f0.append(c0[0][candidate.slot0]); s0.append(c0[1][candidate.slot0]); m0.append(c0[2][candidate.slot0])
        f1.append(c1[0][candidate.slot1]); s1.append(c1[1][candidate.slot1]); m1.append(c1[2][candidate.slot1])
        pairs.append(candidate.action_pair)
    if not pairs:
        return {}
    with torch.no_grad():
        q = _q_scores(
            heads,
            pooled,
            torch.as_tensor(np.asarray(f0), dtype=torch.float32, device=device),
            torch.as_tensor(np.asarray(f1), dtype=torch.float32, device=device),
            species0=torch.as_tensor(s0, dtype=torch.long, device=device),
            move0=torch.as_tensor(m0, dtype=torch.long, device=device),
            species1=torch.as_tensor(s1, dtype=torch.long, device=device),
            move1=torch.as_tensor(m1, dtype=torch.long, device=device),
        ).detach().cpu().numpy()
    return {f"{left}:{right}": float(value) for (left, right), value in zip(pairs, q)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forks", type=Path, required=True)
    parser.add_argument("--typed-vocab", type=Path, required=True)
    parser.add_argument("--simulator-root", type=Path, default=Path("..") / "pokemon-showdown")
    parser.add_argument("--pin", type=Path, default=Path("config/simulator/pokemon_showdown.json"))
    parser.add_argument("--heads", type=Path, default=None, help="Optional Q artifact for mirrored score checks")
    parser.add_argument("--model", type=Path, default=None, help="Q source model when not recorded in --heads")
    parser.add_argument("--sample-count", type=int, default=0, help="Maximum source states (0 = all)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.forks = args.forks.resolve()
    args.typed_vocab = args.typed_vocab.resolve()
    args.simulator_root = args.simulator_root.resolve()
    args.pin = args.pin.resolve()
    args.out = args.out.resolve()
    if not args.forks.is_file() or not args.typed_vocab.is_file() or not args.pin.is_file():
        raise SystemExit("--forks, --typed-vocab, and --pin must point to existing files")
    samples = load_jsonl(args.forks)
    assert_artifact_simulator_pin(samples, SimulatorPin.from_file(args.pin))
    sources = list(_source_map(samples).values())
    if args.sample_count > 0:
        sources = sources[: args.sample_count]
    if not sources:
        raise SystemExit("no self-contained source snapshots found")
    contracts = [source.feature_contract for source in sources if source.feature_contract]
    expected_contract = contracts[0] if contracts else None
    for contract in contracts[1:]:
        assert_contract_compatible(expected_contract, contract, context="symmetry sources")
    requested = build_feature_contract(
        typed_vocab_path=args.typed_vocab,
        mechanics_encoding=bool((expected_contract or {}).get("mechanics_encoding", False)),
    )
    if expected_contract:
        assert_contract_compatible(expected_contract, requested, context="symmetry source")
    q_context = _q_context(args, expected_contract)
    source_rows: dict[str, list] = {}
    for sample in samples:
        source_rows.setdefault(sample.source_state_hash, []).append(sample)
    meta_db = MetaDatabase(live_fetch=False)
    counts = {
        "sources": len(sources),
        "snapshot_restore": 0,
        "summary_swap": 0,
        "packet_matches": 0,
        "mask_matches": 0,
        "roster_matches": 0,
        "candidate_feature_matches": 0,
        "q_score_matches": 0,
        "stored_packet_matches": 0,
        "reward_sign_checks": 0,
        "reward_sign_failures": 0,
    }
    failures: list[dict[str, Any]] = []
    tolerance = 1e-6
    with ShowdownBattleBridge(simulator_root=args.simulator_root) as bridge:
        for source in sources:
            source_hash = source.source_state_hash
            rows = source_rows.get(source_hash, [])
            try:
                bridge.restore(source.snapshot)
                original_request = bridge.request()
                if bridge.snapshot()["state_hash"] != source_hash:
                    raise AssertionError("source snapshot hash differs after restore")
                counts["snapshot_restore"] += 1
                original_packets: dict[str, CounterfactualSource] = {}
                for side in ("p1", "p2"):
                    rebuilt, _view, mask0, mask1, request = _view_and_source(
                        bridge,
                        battle_id=source.battle_id or source_hash,
                        state_index=_state_index(source),
                        history=[],
                        typed_vocab=args.typed_vocab,
                        feature_contract=dict(expected_contract or requested),
                        meta_db=meta_db,
                        agent_side=side,
                    )
                    # Rebuilt hashes are the full simulator source hash, not
                    # the perspective packet, so retain only packet fields.
                    original_packets[side] = rebuilt
                    current_masks = (mask0.tolist(), mask1.tolist())
                    if side == source.agent_side:
                        stored = _packet(source)
                        actual = _packet(rebuilt)
                        if stored["tokens"] == actual["tokens"] and stored["mask_slot0"] == current_masks[0] and stored["mask_slot1"] == current_masks[1]:
                            counts["stored_packet_matches"] += 1
                        else:
                            failures.append({"source": source_hash, "kind": "stored_packet", "side": side})
                original_state = source.snapshot
                mirrored_state = mirror_snapshot(original_state)
                if stable_state_hash(mirrored_state) == source_hash:
                    raise AssertionError("mirror did not change serialized side state")
                bridge.restore(mirrored_state)
                mirrored_request = bridge.request()
                if not _summary_swap_ok(original_request, mirrored_request):
                    raise AssertionError("serialized side summaries did not swap")
                counts["summary_swap"] += 1
                mirrored_packets: dict[str, CounterfactualSource] = {}
                for side in ("p1", "p2"):
                    rebuilt, _view, mask0, mask1, _request = _view_and_source(
                        bridge,
                        battle_id=source.battle_id or source_hash,
                        state_index=_state_index(source),
                        history=[],
                        typed_vocab=args.typed_vocab,
                        feature_contract=dict(expected_contract or requested),
                        meta_db=meta_db,
                        agent_side=side,
                    )
                    mirrored_packets[side] = rebuilt
                for side in ("p1", "p2"):
                    counterpart = _opposite(side)
                    left = _packet(original_packets[side])
                    right = _packet(mirrored_packets[counterpart])
                    if left["tokens"] != right["tokens"]:
                        raise AssertionError(f"token packet mismatch {side}->{counterpart}")
                    counts["packet_matches"] += 1
                    if left["mask_slot0"] != right["mask_slot0"] or left["mask_slot1"] != right["mask_slot1"]:
                        raise AssertionError(f"action mask mismatch {side}->{counterpart}")
                    counts["mask_matches"] += 1
                    if left["roster_species"] != right["roster_species"]:
                        raise AssertionError(f"roster order mismatch {side}->{counterpart}")
                    counts["roster_matches"] += 1
                    if left["request_type"] != right["request_type"] or left["force_switch"] != right["force_switch"]:
                        raise AssertionError(f"request metadata mismatch {side}->{counterpart}")
                    f_left = _features(left["tokens"], left["roster_species"], args.typed_vocab)
                    f_right = _features(right["tokens"], right["roster_species"], args.typed_vocab)
                    if all(
                        np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2])
                        for a, b in zip(f_left, f_right)
                    ):
                        counts["candidate_feature_matches"] += 1
                    else:
                        raise AssertionError(f"candidate feature mismatch {side}->{counterpart}")
                    if q_context is not None and side == source.agent_side:
                        q_left = _score_actions(q_context[0], q_context[1], original_packets[side], rows, args.typed_vocab, args.device)
                        q_right = _score_actions(q_context[0], q_context[1], mirrored_packets[counterpart], rows, args.typed_vocab, args.device)
                        if q_left and q_right and set(q_left) == set(q_right) and all(abs(q_left[k] - q_right[k]) <= tolerance for k in q_left):
                            counts["q_score_matches"] += 1
                        elif q_left or q_right:
                            raise AssertionError("Q score mismatch on mirrored packet")
                for row in rows:
                    if row.return_value is not None and row.terminal_status in {"win", "loss", "tie"}:
                        if _reward_status_ok(row.terminal_status, row.return_value):
                            counts["reward_sign_checks"] += 1
                        else:
                            counts["reward_sign_failures"] += 1
            except Exception as exc:  # keep the audit report complete for all sources
                failures.append({"source": source_hash, "kind": "exception", "error": repr(exc)})
    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "forks": str(args.forks),
        "forks_sha256": _sha256(args.forks),
        "simulator_root": str(args.simulator_root),
        "simulator_pin": str(args.pin),
        "typed_vocab": str(args.typed_vocab),
        "typed_vocab_sha256": vocab_fingerprint(args.typed_vocab),
        "q_heads": str(args.heads) if args.heads else None,
        "counts": counts,
        "failures": failures,
        "status": "pass" if not failures else "fail",
        "interpretation": (
            "Structural mirrored-packet audit only; no dynamic paired battle or promotion decision."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
