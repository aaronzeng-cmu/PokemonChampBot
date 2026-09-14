"""Pure helpers for replacing censored counterfactual rows."""

from __future__ import annotations

import json
from typing import Iterable

from src.doubles.rl.state_fork_collector import ForkSample


def rollout_key(sample: ForkSample) -> tuple[str, str, int | None, int | None, str]:
    """Identify one source/action/opponent/future-seed rollout."""

    candidate = sample.candidate
    if candidate is None and isinstance(sample.action, dict):
        try:
            from src.doubles.rl.state_fork_collector import CounterfactualCandidate

            candidate = CounterfactualCandidate.from_dict(sample.action)
        except (TypeError, ValueError):
            candidate = None
    return (
        str(sample.source_state_hash),
        str(sample.opponent_policy_id),
        candidate.slot0 if candidate is not None else None,
        candidate.slot1 if candidate is not None else None,
        json.dumps(sample.prng_seed, sort_keys=True, separators=(",", ":")),
    )


def is_censored(sample: ForkSample) -> bool:
    return bool(sample.censored or not sample.terminal or sample.return_value is None)


def merge_recensored_rows(
    original: Iterable[ForkSample],
    replacements: Iterable[ForkSample],
) -> tuple[list[ForkSample], dict[str, int]]:
    """Keep every labeled original row and replace censored keys exactly once.

    Terminal rows are never recollected or discarded.  If a key has multiple
    old censored rows (for example the original 16- and 32-turn attempts),
    they are removed as a group and the single longer-horizon replacement is
    retained.  The returned counts make this policy explicit in reports.
    """

    original_rows = list(original)
    replacement_rows = list(replacements)
    replacement_by_key = {rollout_key(row): row for row in replacement_rows}
    # Only keys for which a replacement was actually produced are removed.
    # This matters for bounded smoke runs and for recoverable partial jobs:
    # untouched censored rows must not silently disappear from the artifact.
    replaced_keys = set(replacement_by_key)
    merged: list[ForkSample] = []
    preserved_terminal = 0
    dropped_censored = 0
    for row in original_rows:
        key = rollout_key(row)
        if key in replaced_keys:
            if is_censored(row):
                dropped_censored += 1
                continue
            # A terminal result for a key wins over a historical censored
            # retry.  It is retained byte-for-byte.
            preserved_terminal += 1
        merged.append(row)
    merged.extend(replacement_by_key.values())
    return merged, {
        "original_rows": len(original_rows),
        "replacement_rows": len(replacement_by_key),
        "dropped_censored_rows": dropped_censored,
        "preserved_terminal_rows": preserved_terminal,
        "merged_rows": len(merged),
    }
