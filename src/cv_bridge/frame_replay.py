"""Raw image replay and timing diagnostics; no emulator or input connection."""
from __future__ import annotations

import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np

from src.cv_bridge.frame_stream import FramePacket


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def perception_runtime(perception: Any) -> dict[str, Any]:
    recognizer = getattr(perception, "sprite_matcher", None)
    return {
        "recognizer": type(recognizer).__name__ if recognizer is not None else None,
        "cnn_loaded": getattr(recognizer, "_cnn", None) is not None,
        "cnn_failed": bool(getattr(recognizer, "_cnn_failed", False)),
        "ocr_gpu": getattr(perception, "ocr_gpu", None),
    }


def recording_metadata(loop: Any) -> dict[str, Any]:
    base = Path(__file__).resolve().parent
    vocab_path = os.environ.get("POKEMON_TYPED_VOCAB")
    return {
        "battle_format": loop.battle_format, "execute_taps": loop.execute_taps,
        "capture_interval_s": loop.capture_interval, "poll_interval_s": loop.poll_interval,
        "capture_backend": getattr(loop.bridge, "capture_backend", "custom"),
        "buffer_size": loop.frame_buffer_size, "stability_frames": loop.stability_frames,
        "max_frame_age_s": loop.max_frame_age,
        "manual_preview": loop._manual_preview_mode(),
        "shadow_observation": loop._shadow_observation,
        "has_policy": loop.policy is not None,
        "temporal_control": loop.temporal_control,
        "perception_runtime": perception_runtime(loop.perception),
        "typed_vocab_sha256": _digest(Path(vocab_path)) if vocab_path else None,
        "ocr_enabled": getattr(loop.perception, "ocr_enabled", None),
        "coordinates": getattr(loop.perception, "coords", None),
        "confidence_threshold": getattr(loop.perception, "confidence_threshold", 0.85),
        "team_contract": loop.team_contract.as_dict() if loop.team_contract is not None else None,
        "team_pool": [team.as_dict() for team in getattr(loop, "team_pool", ())],
        "policy": loop.policy.contract_metadata() if hasattr(loop.policy, "contract_metadata") else None,
        "environment": {key: os.environ.get(key) for key in
                        ("POKEMON_TYPED_VOCAB", "POKEMON_MECHANICS_ENCODING")},
        "source_sha256": {path.name: _digest(path) for path in sorted(base.glob("*.py"))},
        "replay_scope": "perception/state and decision opportunities; no policy or tap simulation",
    }


def snapshot_encoding(root: Path, metadata: dict[str, Any]) -> None:
    source = metadata.get("environment", {}).get("POKEMON_TYPED_VOCAB")
    if source:
        data = Path(source).read_bytes()
        if hashlib.sha256(data).hexdigest() != metadata["typed_vocab_sha256"]:
            raise ValueError("typed vocabulary changed before capture")
        (root / "typed_vocab.json").write_bytes(data)


def restore_encoding(root: Path, metadata: dict[str, Any]) -> None:
    for key, value in metadata.get("environment", {}).items():
        if key not in {"POKEMON_TYPED_VOCAB", "POKEMON_MECHANICS_ENCODING"}:
            continue
        if value is None:
            os.environ.pop(key, None)
        else:
            if key == "POKEMON_TYPED_VOCAB":
                path = root / "typed_vocab.json"
                if _digest(path) != metadata.get("typed_vocab_sha256"):
                    raise ValueError("recorded typed vocabulary checksum mismatch")
                value = str(path.resolve())
            os.environ[key] = value


def snapshot_team(root: Path, contract: Any) -> None:
    if contract is None:
        return
    for name, source, expected in (
        ("team_profile.json", contract.profile_path, contract.profile_sha256),
        ("team_export.txt", contract.showdown_export_path, contract.showdown_sha256),
        ("team_manifest.json", contract.manifest_path, contract.manifest_sha256),
    ):
        data = source.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"team artifact changed before capture: {source}")
        (root / name).write_bytes(data)


def restore_team(root: Path, metadata: dict[str, Any]) -> Any:
    from src.cv_bridge.team_contract import LiveTeamContract

    team = metadata.get("team_contract")
    if team is None:
        return None
    for name, key in (("team_profile.json", "profile_sha256"),
                      ("team_export.txt", "showdown_sha256"),
                      ("team_manifest.json", "manifest_sha256")):
        if _digest(root / name) != team[key]:
            raise ValueError(f"recorded team artifact checksum mismatch: {name}")
    return LiveTeamContract(
        manifest_path=root / "team_manifest.json", team_id=team["team_id"],
        profile_path=root / "team_profile.json", showdown_export_path=root / "team_export.txt",
        profile_sha256=team["profile_sha256"], showdown_sha256=team["showdown_sha256"],
        species=tuple(sorted(team["species"])), ordered_species=tuple(team["species"]),
        moves={key: tuple(value) for key, value in team["moves"].items()},
        authoritative_regulation=team["authoritative_regulation"],
    )


class RecordedFrames:
    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.metadata = json.loads((self.root / "recording.json").read_text(encoding="utf-8"))
        if self.metadata.get("schema_version") != 1:
            raise ValueError("unsupported recording schema")
        self.events = []
        for number, line in enumerate((self.root / "frames.jsonl").read_text(encoding="utf-8").splitlines(), 1):
            try:
                self.events.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid recording journal at line {number}; preserve it for recovery") from exc
        self.frames = sorted((row for row in self.events if row["kind"] == "frame"),
                             key=lambda row: row["frame_id"])
        self.by_id = {row["frame_id"]: row for row in self.frames}
        if len(self.by_id) != len(self.frames):
            raise ValueError("duplicate frame IDs")
        last_time = -math.inf
        for row in self.frames:
            start, end = row["capture_started_s"], row["capture_finished_s"]
            if not (math.isfinite(start) and math.isfinite(end)) or start < last_time or end < start:
                raise ValueError("invalid or non-monotonic capture timing")
            last_time = end
        self.processed = [row for row in self.events if row["kind"] == "process_started"]

    def packet(self, row: dict[str, Any]) -> FramePacket:
        path = (self.root / row["path"]).resolve()
        if not path.is_relative_to(self.root / "frames"):
            raise ValueError("frame path leaves the recording's frames directory")
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"frame checksum mismatch: {row['frame_id']}")
        import numpy as np
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None or list(image.shape) != row["shape"]:
            raise ValueError(f"invalid frame image: {row['frame_id']}")
        image.setflags(write=False)
        return FramePacket(row["frame_id"], row["capture_started_s"],
                           row["capture_finished_s"], row["timestamp_utc"], image,
                           row.get("capture_metrics"))

    def diagnostics(self) -> dict[str, Any]:
        captures = sorted((row for row in self.events if row["kind"] == "capture"),
                          key=lambda row: row["frame_id"])
        threshold = 2 * float(self.metadata.get("capture_interval_s", 0.15))
        gaps = [{"after_frame_id": a["frame_id"], "before_frame_id": b["frame_id"],
                 "duration_s": b["capture_started_s"] - a["capture_started_s"]}
                for a, b in zip(captures, captures[1:])
                if b["capture_started_s"] - a["capture_started_s"] > threshold]
        saved, seen = set(self.by_id), {row["frame_id"] for row in self.processed}
        captured = {row["frame_id"] for row in captures}
        def distribution(values):
            values = [float(value) for value in values if value is not None and math.isfinite(value)]
            return {"count": len(values),
                    "p50_s": float(np.median(values)) if values else None,
                    "p95_s": float(np.percentile(values, 95)) if values else None,
                    "max_s": max(values) if values else None}

        duration = captures[-1]["capture_finished_s"] - captures[0]["capture_started_s"] if captures else 0
        capture_stages = ("adb_elapsed_s", "decompress_s", "decode_s", "rotate_s", "copy_s")
        batches = [row for row in self.events if row["kind"] == "evidence_batch"]
        return {
            "captured_frames": len(captures), "saved_frames": len(saved),
            "processed_frames": len(self.processed),
            "saved_but_unprocessed_ids": sorted(saved - seen),
            "captured_but_unsaved_ids": sorted(captured - saved),
            "processed_but_unsaved_ids": sorted(seen - saved),
            "capture_failures": sum(row["kind"] == "capture_failure" for row in self.events),
            "capture_errors": [row["error"] for row in self.events
                               if row["kind"] == "capture_end" and not row["complete"]],
            "archive_drops": sum(row["kind"] == "archive_drop" for row in self.events),
            "observation_waits": sum(row["kind"] == "observation_wait" for row in self.events),
            "capture_gaps": gaps, "gap_threshold_s": threshold,
            "max_capture_duration_s": max((row["capture_duration_s"] for row in captures), default=0),
            "max_observed_frame_age_s": max((row["frame_age_s"] for row in self.processed), default=0),
            "archive_closed_cleanly": any(row["kind"] == "archive_end" and row["complete"] for row in self.events),
            "capture_fps": len(captures) / duration if duration > 0 else 0,
            "capture_duration": distribution(row["capture_duration_s"] for row in captures),
            "capture_backend_counts": dict(Counter(row.get("capture_metrics", {}).get("backend", "unknown") for row in captures)),
            "capture_stages": {
                stage: distribution(row.get("capture_metrics", {}).get(stage) for row in captures)
                for stage in capture_stages
            },
            "archive_stages": {
                stage: distribution(row.get("archive_metrics", {}).get(stage) for row in self.frames)
                for stage in ("queue_wait_s", "encode_s", "write_s")
            },
            "processing_duration": distribution(row.get("processing_duration_s") for row in self.events if row["kind"] == "processed"),
            "observed_frame_age": distribution(row.get("frame_age_s") for row in self.processed),
            "evidence_lost_ids": sorted({frame_id for row in batches for frame_id in row.get("lost_ids", [])}),
            "evidence_timing_gaps": [gap for row in batches for gap in row.get("timing_gaps", [])],
        }

    def schedule(self, *, mode: str = "all", processing_delay_s: float = 0,
                 drop_every: int = 0) -> Iterator[tuple[dict[str, Any], float]]:
        if mode not in {"all", "observed", "latest", "buffered"}:
            raise ValueError("mode must be all, observed, latest, or buffered")
        if not math.isfinite(processing_delay_s) or processing_delay_s < 0 or drop_every < 0:
            raise ValueError("delay and drop interval must be nonnegative")
        if mode not in {"latest", "buffered"} and processing_delay_s:
            raise ValueError("processing delay applies only to latest or buffered mode")
        rows = [row for index, row in enumerate(self.frames, 1)
                if not drop_every or index % drop_every]
        retained = {row["frame_id"] for row in rows}
        if mode == "observed":
            if not self.processed:
                raise ValueError("observed replay requires recorded process_started events")
            missing = {row["frame_id"] for row in self.processed} - set(self.by_id)
            if missing:
                raise ValueError(f"observed frames were not archived: {sorted(missing)}")
            for row in self.processed:
                if row["frame_id"] in retained:
                    yield self.by_id[row["frame_id"]], row["observed_at_s"]
        elif mode == "all":
            for row in rows:
                yield row, row["capture_finished_s"]
        else:
            # Virtual capture time. No real sleeps and no future frames during
            # processing: pick the newest frame available at the next poll.
            available_at = -math.inf
            index = 0
            delay = processing_delay_s + float(self.metadata.get("poll_interval_s", 0))
            while index < len(rows):
                available_at = max(available_at, rows[index]["capture_finished_s"])
                while index + 1 < len(rows) and rows[index + 1]["capture_finished_s"] <= available_at:
                    index += 1
                row = rows[index]
                max_age = self.metadata.get("max_frame_age_s")
                if max_age is None or available_at - row["capture_started_s"] <= max_age:
                    yield row, available_at
                    available_at += delay
                index += 1


class ReplayBridge:
    """A sealed bridge: same-frame reads are allowed; physical input is impossible."""
    def __init__(self):
        self.current: FramePacket | None = None

    def get_screen(self):
        return self.current.image if self.current is not None else None

    def tap(self, *_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("raw-frame replay cannot send input")

    swipe = tap


def check_labels(observations: list[dict[str, Any]], labels: list[dict[str, Any]]) -> dict[str, Any]:
    """Human-labeled frame windows: required evidence plus wrong-state decisions."""
    checks = []
    unsafe_ids: set[int] = set()
    for label in labels:
        start, end = label["start_frame_id"], label["end_frame_id"]
        if end < start or not any(key in label for key in ("state", "actives", "preview_slots", "decided")):
            raise ValueError("labels need an ordered frame window and at least one expectation")
        window = [row for row in observations if start <= row["source_frame"]["frame_id"] <= end]

        def identities_match(row: dict[str, Any]) -> bool:
            actual = row.get("tracked_actives", {})
            return all((actual.get(slot, {}).get("species") if actual.get(slot, {}).get("active") else None) == species
                       for slot, species in label.get("actives", {}).items())

        matches = [row for row in window if identities_match(row)
                   and ("state" not in label or row.get("state") == label["state"])
                   and ("decided" not in label or bool(row.get("decided")) == label["decided"])
                   and ("preview_slots" not in label or row.get("preview_slots") == label["preview_slots"])]
        if label.get("decided") is False and any(row.get("decided") for row in window):
            matches = []
        for row in window:
            if row.get("decided") and not identities_match(row):
                unsafe_ids.add(row["source_frame"]["frame_id"])
        checks.append({"label": label, "passed": bool(matches),
                       "matching_frame_ids": [row["source_frame"]["frame_id"] for row in matches]})
    return {"status": "passed" if labels and all(row["passed"] for row in checks) and not unsafe_ids
            else "failed" if labels else "unlabeled",
            "checks": checks, "wrong_identity_decision_frame_ids": sorted(unsafe_ids),
            "missed_decision_windows": sum(not row["passed"] and row["label"].get("decided") is True for row in checks)}


def replay(recording: RecordedFrames, loop: Any, *, mode: str = "all",
           processing_delay_s: float = 0, drop_every: int = 0,
           labels: list[dict[str, Any]] | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if loop.execute_taps or not isinstance(loop.bridge, ReplayBridge):
        raise ValueError("replay requires a no-tap loop with ReplayBridge")
    observations = []
    after_id = 0
    evidence_only = {row["frame_id"]: row.get("evidence_only", False) for row in recording.processed}
    # Observed mode must restore loss evidence as well as the selected pixels.
    # Otherwise a capture that correctly paused could replay as a false success.
    gap_boundaries = set()
    for event in recording.events:
        if event["kind"] == "evidence_batch":
            selected = event.get("selected_ids", [])
            boundaries = [missing + 1 for missing in event.get("lost_ids", [])]
            boundaries.extend(gap["before_frame_id"] for gap in event.get("timing_gaps", []))
            for boundary in boundaries:
                next_frame = next((fid for fid in selected if fid >= boundary), None)
                if next_frame is not None:
                    gap_boundaries.add(next_frame)
    retained_rows = [row for index, row in enumerate(recording.frames, 1) if not drop_every or index % drop_every]
    try:
        for row, observed_at in recording.schedule(mode=mode, processing_delay_s=processing_delay_s,
                                                   drop_every=drop_every):
            packet = recording.packet(row)
            loop.bridge.current = packet
            if mode == "buffered":
                packets = [recording.packet(r) for r in retained_rows if after_id < r["frame_id"] <= row["frame_id"]]
                observations.extend(loop.process_buffered_packets(packets, after_id=after_id, observed_at_s=observed_at))
                after_id = row["frame_id"]
            else:
                if mode == "observed" and any(after_id < fid <= packet.frame_id for fid in gap_boundaries):
                    loop._board_reconciler.note_gap()
                observations.append(loop.process_packet(packet, observed_at_s=observed_at,
                                    evidence_only=evidence_only.get(packet.frame_id, False) if mode == "observed" else False))
                after_id = packet.frame_id
            if loop._stop_after_battles:
                break
    finally:
        loop.close()
    recorded_observations = {row["frame_id"]: row["observation"] for row in recording.events
                             if row["kind"] == "processed"}
    differences = []
    for row in observations:
        frame_id = row["source_frame"]["frame_id"]
        old = recorded_observations.get(frame_id)
        if old is None:
            continue
        changed = {key: {"recorded": old.get(key), "replayed": row.get(key)}
                   for key in ("state", "tracked_actives", "preview_slots", "decided")
                   if old.get(key) != row.get(key)}
        if changed:
            differences.append({"frame_id": frame_id, "fields": changed})
    return observations, {
        "mode": mode, "processing_delay_s": processing_delay_s, "drop_every": drop_every,
        "replayed_frame_ids": [row["source_frame"]["frame_id"] for row in observations],
        "decision_opportunities": sum(bool(row.get("decided")) for row in observations),
        "historical_evidence_frames": sum(bool(row["source_frame"].get("evidence_only")) for row in observations),
        "reconciliation_waits": sum(row.get("reconciliation", {}).get("status") in {"awaiting", "unresolved"} for row in observations),
        "diagnostics": recording.diagnostics(), "labels": check_labels(observations, labels or []),
        "differences_from_recorded": differences,
        "first_difference_frame_id": differences[0]["frame_id"] if differences else None,
        "scope": "raw pixels through current perception/state; no policy or tap execution",
    }
