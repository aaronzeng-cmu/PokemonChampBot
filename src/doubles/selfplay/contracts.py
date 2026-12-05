"""Actor DTOs deliberately contain no simulator object or trusted snapshot."""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Observation:
    data: dict[str, Any]


@dataclass(frozen=True)
class DecisionRequest:
    data: dict[str, Any]

    @property
    def requires_action(self) -> bool:
        return self.data["requires_action"]

    def choose(self, rng: random.Random) -> dict | None:
        """Uniform legal joint diagnostic actor; not a strength baseline."""
        if not self.requires_action:
            return None
        result = {"decision_id": self.data["decision_id"]}
        if self.data["phase"] == "preview":
            result["order"] = rng.choice(self.data["preview_orders"])
        else:
            result["codes"] = rng.choice(self.data["legal_pairs"])
        return result


@dataclass(frozen=True)
class ActorView:
    observation: Observation
    request: DecisionRequest

    @classmethod
    def from_json(cls, data: dict) -> "ActorView":
        if data["observation"]["schema"] != "observation-v1" or data["request"]["schema"] != "decision-request-v2":
            raise ValueError("Unsupported actor contract")
        return cls(Observation(data["observation"]), DecisionRequest(data["request"]))

    def deterministic_test_logits(self) -> list[int]:
        """Input-sensitive diagnostic for leakage tests, not a learned policy.

        An identical actor input must produce bit-identical logits. This actor
        receives neither a pool, side handle, PRNG nor simulator state.
        """
        raw = json.dumps({"observation": self.observation.data, "request": self.request.data},
                         sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
        return [int.from_bytes(hashlib.sha256(raw + i.to_bytes(2, "big")).digest()[:4], "big")
                for i in range(self.request.data["codec_size"])]
