"""Replay a shared-frame recording through real perception and ShadowLoop.

No ADB connection is constructed. Time is simulated from recorded timestamps;
OCR runs at the available machine speed without changing which frames are chosen.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.cv_bridge.frame_replay import RecordedFrames


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New directory for replay outputs")
    parser.add_argument("--mode", choices=("all", "observed", "latest", "buffered"), default="all")
    parser.add_argument("--temporal-control", action="store_true", help="Evaluate the new reconciliation gates on an older recording")
    parser.add_argument("--processing-delay", type=float, default=0, help="Virtual processing seconds in latest or buffered mode")
    parser.add_argument("--drop-every", type=int, default=0, help="Drop every Nth archived frame (0 disables)")
    parser.add_argument("--labels", type=Path, help="JSON list of human-labeled frame windows")
    parser.add_argument("--inspect-only", action="store_true", help="Report capture diagnostics without perception")
    parser.add_argument("--no-ocr", action="store_true", help="State-only diagnostic; not a full perception validation")
    parser.add_argument("--ocr-gpu", choices=("auto", "on", "off"), default="auto")
    args = parser.parse_args()
    recording = RecordedFrames(args.recording)
    list(recording.schedule(mode=args.mode, processing_delay_s=args.processing_delay,
                            drop_every=args.drop_every))
    args.output.mkdir(parents=True, exist_ok=False)
    if args.inspect_only:
        report = recording.diagnostics()
    else:
        # Encoding modules read these switches on import. Preserve the recorded
        # representation when current perception builds model inputs.
        from src.cv_bridge.frame_replay import ReplayBridge, perception_runtime, replay, restore_encoding, restore_team
        restore_encoding(recording.root, recording.metadata)
        from src.cv_bridge.perception import PerceptionModule
        from src.cv_bridge.shadow_loop import ShadowLoop

        meta = recording.metadata
        contract = restore_team(recording.root, meta)
        team_pool = tuple(restore_team(recording.root / "team_pool" / str(index), {"team_contract": team})
                          for index, team in enumerate(meta.get("team_pool", [])))
        perception = PerceptionModule(
            coordinates=meta.get("coordinates"),
            confidence_threshold=meta.get("confidence_threshold", 0.85),
            ocr_enabled=bool(meta.get("ocr_enabled", True)) and not args.no_ocr,
            ocr_gpu={"auto": None, "on": True, "off": False}[args.ocr_gpu],
        )
        loop = ShadowLoop(
            bridge=ReplayBridge(), perception=perception,
            battle_format=meta.get("battle_format", "doubles"),
            # An inert policy preserves decision indexing/context generation.
            policy=(lambda _obs, _masks: None) if meta.get("has_policy") else None,
            execute_taps=False, save_screenshots=False, save_battle_log=True,
            screenshot_dir=args.output, team_contract=contract,
            team_pool=team_pool,
            stability_frames=meta.get("stability_frames", 1),
            manual_preview=meta.get("manual_preview", False),
            shadow_observation=meta.get("shadow_observation", False),
            temporal_control=args.temporal_control or meta.get("temporal_control", False) or args.mode == "buffered",
            frame_buffer_size=meta.get("buffer_size", 32),
            max_frame_age=meta.get("max_frame_age_s", 2.0),
        )
        if contract is not None:
            loop.tracker.load_player_team_file(contract.profile_path)
            if loop.validate_configured_team().get("status") != "ok":
                raise ValueError("recorded team does not satisfy its contract")
            perception.set_own_team(loop.tracker.known_team_species)
        labels = json.loads(args.labels.read_text(encoding="utf-8")) if args.labels else []
        observations, report = replay(
            recording, loop, mode=args.mode, processing_delay_s=args.processing_delay,
            drop_every=args.drop_every, labels=labels,
        )
        report["ocr_enabled"] = perception.ocr_enabled
        report["perception_runtime"] = perception_runtime(perception)
        report["source_recording"] = str(recording.root)
        report["source_was_tap_enabled"] = bool(meta.get("execute_taps"))
        from src.cv_bridge.frame_replay import _digest
        source_root = Path(__file__).resolve().parents[1] / "src" / "cv_bridge"
        report["changed_source_files"] = [name for name, checksum in meta.get("source_sha256", {}).items()
                                           if not (source_root / name).is_file() or _digest(source_root / name) != checksum]
        with (args.output / "observations.jsonl").open("w", encoding="utf-8") as handle:
            for row in observations:
                handle.write(json.dumps(row, default=str) + "\n")
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Replay report: {(args.output / 'report.json').resolve()}")
    return 1 if report.get("labels", {}).get("status") == "failed" else 0


if __name__ == "__main__":
    raise SystemExit(main())
