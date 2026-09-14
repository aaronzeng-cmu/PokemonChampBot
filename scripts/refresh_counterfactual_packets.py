#!/usr/bin/env python3
"""Refresh serialized observation packets without recollecting rollouts.

Counterfactual rows retain terminal labels and simulator provenance.  This
utility restores each existing source snapshot and rebuilds only the
perspective packet, masks, roster, and request metadata with the current
orientation-neutral encoder.  It is intended for repairing artifacts created
before the p1/p2 imputation fix; no action is simulated and no reward is
changed.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_counterfactual_pilot import _view_and_source  # noqa: E402
from src.core.data.typed_vocab import vocab_fingerprint  # noqa: E402
from src.doubles.planning.meta_database import MetaDatabase  # noqa: E402
from src.doubles.rl.state_fork_collector import (  # noqa: E402
    ShowdownBattleBridge,
    SimulatorPin,
    assert_artifact_simulator_pin,
    load_jsonl,
    write_jsonl,
)


_STATE_INDEX_RE = re.compile(r"(?:^|:)state_(\d+)$")


def _state_index(source) -> int:
    match = _STATE_INDEX_RE.search(str(source.source_state_id or ""))
    return int(match.group(1)) if match else 0


def refresh_sources(samples, *, bridge, typed_vocab: Path, meta_db: MetaDatabase):
    source_cache = {}
    refreshed = 0
    current_frame_updates = 0
    for sample in samples:
        source = sample.source
        if source is None:
            continue
        cached = source_cache.get(source.source_state_hash)
        if cached is None:
            bridge.restore(source.snapshot)
            feature_contract = dict(source.feature_contract or {})
            rebuilt, _view, mask0, mask1, _request = _view_and_source(
                bridge,
                battle_id=source.battle_id or source.source_state_hash,
                state_index=_state_index(source),
                history=[],
                typed_vocab=typed_vocab,
                feature_contract=feature_contract,
                meta_db=meta_db,
                agent_side=source.agent_side,
            )
            old_tokens = np.asarray(source.tokens, dtype=np.int64)
            new_tokens = np.asarray(rebuilt.tokens, dtype=np.int64)
            if old_tokens.ndim == 2 and new_tokens.ndim == 2 and old_tokens.shape == new_tokens.shape:
                # Preserve historical trajectory frames; the source snapshot
                # is sufficient to rebuild the current frame exactly, while
                # prior frames may carry valid turn history that is not
                # serialized separately.
                new_tokens = old_tokens.copy()
                new_tokens[-13:] = np.asarray(rebuilt.tokens)[-13:]
                current_frame_updates += 1
            cached = replace(
                source,
                tokens=new_tokens.tolist(),
                mask_slot0=mask0.tolist(),
                mask_slot1=mask1.tolist(),
                roster_species=rebuilt.roster_species,
                request_type=rebuilt.request_type,
                force_switch=rebuilt.force_switch,
            )
            source_cache[source.source_state_hash] = cached
            refreshed += 1
        if sample.source is not cached:
            sample = replace(sample, source=cached)
        yield sample
    return refreshed, current_frame_updates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forks", type=Path, required=True)
    parser.add_argument("--typed-vocab", type=Path, required=True)
    parser.add_argument("--simulator-root", type=Path, default=Path("..") / "pokemon-showdown")
    parser.add_argument("--pin", type=Path, default=Path("config/simulator/pokemon_showdown.json"))
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.forks = args.forks.resolve()
    args.typed_vocab = args.typed_vocab.resolve()
    args.simulator_root = args.simulator_root.resolve()
    args.pin = args.pin.resolve()
    args.out_dir = args.out_dir.resolve()
    samples = load_jsonl(args.forks)
    assert_artifact_simulator_pin(samples, SimulatorPin.from_file(args.pin))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    meta_db = MetaDatabase(live_fetch=False)
    with ShowdownBattleBridge(simulator_root=args.simulator_root) as bridge:
        refreshed_iter = refresh_sources(
            samples,
            bridge=bridge,
            typed_vocab=args.typed_vocab,
            meta_db=meta_db,
        )
        refreshed_samples = list(refreshed_iter)
        refreshed = len({s.source_state_hash for s in refreshed_samples if s.source is not None})
    forks_out = args.out_dir / "forks.jsonl"
    rows_written = write_jsonl(forks_out, refreshed_samples)
    sources = {}
    for sample in refreshed_samples:
        if sample.source is not None:
            sources.setdefault(sample.source_state_hash, sample.source)
    sources_out = args.out_dir / "sources.jsonl"
    sources_out.write_text(
        "".join(json.dumps(source.to_dict(), ensure_ascii=False) + "\n" for source in sources.values()),
        encoding="utf-8",
    )
    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_forks": str(args.forks),
        "output_forks": str(forks_out),
        "output_sources": str(sources_out),
        "input_rows": len(samples),
        "output_rows": rows_written,
        "sources_refreshed": refreshed,
        "source_count": len(sources),
        "typed_vocab": str(args.typed_vocab),
        "typed_vocab_sha256": vocab_fingerprint(args.typed_vocab),
        "labels_recollected": False,
        "rollouts_recollected": False,
        "terminal_labels_preserved": True,
        "status": "completed",
    }
    report_path = args.out_dir / "packet_refresh_report.json"
    report["report"] = str(report_path)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

