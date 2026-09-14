"""Measure dense-checkpoint drift relative to a recovered V3a encoder."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import torch


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_state(path: Path) -> dict[str, torch.Tensor]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload.get("state_dict") or payload.get("model_state_dict")
    if not isinstance(state, dict):
        raise ValueError(f"{path} has no state dict")
    return {key: value.detach().cpu() for key, value in state.items() if key.startswith("encoder.")}


def _checkpoint_state(path: Path) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload.get("model_state_dict") or payload.get("state_dict")
    if not isinstance(state, dict):
        raise ValueError(f"{path} has no model state dict")
    return payload, {key: value.detach().cpu() for key, value in state.items()}


def _measure(source: dict[str, torch.Tensor], target: dict[str, torch.Tensor]) -> dict[str, Any]:
    mapped: dict[str, torch.Tensor] = {}
    missing: list[str] = []
    for key, value in source.items():
        target_key = f"v3a_encoder.{key}"
        if target_key not in target:
            missing.append(target_key)
        else:
            mapped[key] = target[target_key]
    if missing:
        raise ValueError(f"checkpoint is missing {len(missing)} V3a tensors, e.g. {missing[:3]}")

    layer_numbers = [
        int(match.group(1))
        for key in source
        if (match := re.match(r"encoder\.layers\.(\d+)\.", key))
    ]
    final_layer = max(layer_numbers) if layer_numbers else None
    groups: dict[str, list[str]] = {"all_encoder": list(source)}
    if final_layer is not None:
        prefix = f"encoder.layers.{final_layer}."
        groups["final_encoder_block"] = [key for key in source if key.startswith(prefix)]

    result: dict[str, Any] = {"final_encoder_layer": final_layer, "groups": {}}
    for name, keys in groups.items():
        source_sq = 0.0
        diff_sq = 0.0
        max_abs = 0.0
        changed = 0
        for key in keys:
            before = source[key].float()
            after = mapped[key].float()
            delta = after - before
            source_sq += float(torch.sum(before * before))
            diff_sq += float(torch.sum(delta * delta))
            max_abs = max(max_abs, float(torch.max(torch.abs(delta))))
            changed += int(not torch.equal(source[key], mapped[key]))
        source_norm = source_sq**0.5
        diff_norm = diff_sq**0.5
        result["groups"][name] = {
            "tensor_count": len(keys),
            "changed_tensor_count": changed,
            "source_l2": source_norm,
            "delta_l2": diff_norm,
            "relative_l2": diff_norm / source_norm if source_norm else None,
            "max_abs_delta": max_abs,
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v3a-checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    source = _source_state(args.v3a_checkpoint)
    report: dict[str, Any] = {
        "schema_version": 1,
        "reference_checkpoint": str(args.v3a_checkpoint),
        "reference_sha256": _sha256(args.v3a_checkpoint),
        "reference_encoder_tensor_count": len(source),
        "checkpoints": {},
    }
    for checkpoint in args.checkpoint:
        payload, state = _checkpoint_state(checkpoint)
        report["checkpoints"][str(checkpoint)] = {
            "sha256": _sha256(checkpoint),
            "encoder_mode": payload.get("encoder_mode"),
            "seed": payload.get("seed"),
            "v3a_checkpoint_sha256": payload.get("v3a_checkpoint_sha256"),
            **_measure(source, state),
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
