"""Reward-aligned transition records and return-to-go utilities."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping
from typing import Any


def discounted_return_to_go(
    rewards: Iterable[float],
    discounts: Iterable[float],
    *,
    terminated: Iterable[bool] | None = None,
    truncated: Iterable[bool] | None = None,
) -> list[float]:
    """Compute exact transition-discounted returns from the final step back.

    A transition's ``discount`` is the multiplier applied to the next state's
    return.  Terminal and truncated transitions must carry zero discount so a
    capped battle cannot leak an unobserved future return into the label.
    """

    reward_values = [float(value) for value in rewards]
    discount_values = [float(value) for value in discounts]
    if len(reward_values) != len(discount_values):
        raise ValueError("rewards and discounts must have equal length")
    terminal_values = (
        [bool(value) for value in terminated]
        if terminated is not None
        else [False] * len(reward_values)
    )
    truncated_values = (
        [bool(value) for value in truncated]
        if truncated is not None
        else [False] * len(reward_values)
    )
    if len(terminal_values) != len(reward_values) or len(truncated_values) != len(
        reward_values
    ):
        raise ValueError("termination flags must match rewards length")
    for index, discount in enumerate(discount_values):
        if not math.isfinite(discount) or not 0.0 <= discount <= 1.0:
            raise ValueError(f"discount at index {index} is outside [0, 1]")
        if (terminal_values[index] or truncated_values[index]) and discount != 0.0:
            raise ValueError(
                "terminal/truncated transitions must have zero discount "
                f"(index {index}, got {discount})"
            )
    result = [0.0] * len(reward_values)
    running = 0.0
    for index in range(len(reward_values) - 1, -1, -1):
        running = reward_values[index] + discount_values[index] * running
        result[index] = running
    return result


def transition_contract_hash(
    reward_contract: Mapping[str, Any], *, schema_version: int = 1
) -> str:
    """Hash the reward/transition schema used by an artifact."""

    payload = {
        "schema_version": int(schema_version),
        "reward_contract": dict(reward_contract),
        "transition_fields": [
            "reward",
            "discount",
            "terminated",
            "truncated",
            "return_to_go",
            "team_assignment",
            "reward_contract_hash",
        ],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def json_safe_transition(value: Any) -> Any:
    """Convert numpy-like transition values to JSON-safe primitives."""

    if hasattr(value, "tolist"):
        return json_safe_transition(value.tolist())
    if isinstance(value, Mapping):
        return {str(key): json_safe_transition(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe_transition(item) for item in value]
    if hasattr(value, "item"):
        try:
            return json_safe_transition(value.item())
        except (TypeError, ValueError):
            pass
    return value

