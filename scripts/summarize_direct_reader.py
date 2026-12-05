"""Offline evidence summary; does not promote extracted text to battle state."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re

from src.cv_bridge.direct_text import plain_text
from src.cv_bridge.battle_log_parser import parse_string
from src.battle_helper.recording_archive import open_recorded_events


def parse_direct_event(text: str) -> dict | None:
    # This is feedback about a rejected action, not a Pokémon using a move.
    restriction = re.fullmatch(r"The (Choice (?:Scarf|Band|Specs)) only allows the use of (.+?)!", text)
    if restriction:
        return {"type": "action_restriction", "reason": "choice_lock",
                "item_name": restriction[1], "allowed_move_name": restriction[2],
                "target": None, "ownership": "unresolved"}
    return parse_string(text, raw=True)


def read_journal(directory: Path) -> list[dict]:
    rows = []
    with open_recorded_events(directory) as stream:
        for line in stream:
            rows.append(json.loads(line))
    return rows


def summarize(directory: Path, signals: Path | None = None) -> dict:
    rows = read_journal(directory)
    frames = [row for row in rows if row["kind"] == "reference_frame"]
    text_rows = [row for row in rows if row["kind"] == "ui_text_candidate"]
    # Candidate subtitle source inferred from rendered formatting and complete
    # sentences. This selection is an analysis heuristic, not a visibility gate.
    candidates = Counter(row["payload"]["object"] for row in text_rows
                         if "<voffset=" in row["payload"]["text"] and
                         re.search(r"\b(?:used|sent out|fainted)\b", plain_text(row["payload"]["text"])))
    subtitles = []
    for row in text_rows:
        payload = row["payload"]
        if payload["object"] not in candidates or not plain_text(payload["text"]):
            continue
        suitable = [frame for frame in frames
                    if row["host_monotonic_ns"] + 200_000_000 <= frame["payload"]["capture_started_ns"]
                    <= row["host_monotonic_ns"] + 2_000_000_000]
        subtitles.append({"journal_sequence": row["sequence"], "object": payload["object"],
                          "text": plain_text(payload["text"]), "raw_text": payload["text"],
                          "host_monotonic_ns": row["host_monotonic_ns"],
                          "reference_frame": suitable[0]["payload"]["file"] if suitable else None,
                          "event_candidate": parse_direct_event(plain_text(payload["text"])),
                          "visually_verified": False})
    report = {
        "schema_version": 1, "session": str(directory),
        "counts": dict(Counter(row["kind"] for row in rows)),
        "text_phases": dict(Counter(row["payload"]["phase"] for row in text_rows)),
        "candidate_subtitle_objects": dict(candidates), "subtitles": subtitles,
        "nonempty_ui_texts": len({row["payload"]["text"] for row in text_rows if row["payload"]["text"]}),
        "clean_finish": bool(rows and rows[-1]["kind"] == "finished"),
        "state_authority": False,
        "limitations": ["Object presence is not screen visibility", "No all-turn recall claim",
                        "100 ms requested polling can miss transient or identical repeated updates",
                        "New-object discovery can lag by the rescan interval plus scan duration",
                        "Reference screenshots do not provide continuous video ground truth"],
    }
    if signals:
        signal_timeline = [row for row in read_journal(signals) if row["kind"] in {
            "command_signal_candidate", "command_signal_unavailable", "finished", "detached"}]
        signal_rows = [row for row in signal_timeline if row["kind"] == "command_signal_candidate"]
        samples = []
        categories = set()
        for index, row in enumerate(signal_timeline[:-1]):
            if row["kind"] != "command_signal_candidate":
                continue
            payload = row["payload"]
            top, moves = payload["top"], payload["moves"]
            if top["animationPlaying"] or moves["animationPlaying"]:
                continue
            category = f"top={top['controllerActive']},moves={moves['controllerActive']}"
            if category in categories:
                continue
            end = signal_timeline[index + 1]["host_monotonic_ns"]
            suitable = [frame for frame in frames
                        if row["host_monotonic_ns"] + 200_000_000 < frame["payload"]["capture_started_ns"]
                        and frame["payload"]["capture_finished_ns"] < end]
            if suitable:
                categories.add(category)
                samples.append({"category": category, "signals": payload,
                                "reference_frame": suitable[0]["payload"]["file"],
                                "visually_verified": False})
        report["command_signal_count"] = len(signal_rows)
        report["command_samples"] = samples
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--signals", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = summarize(args.session, args.signals)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
    print(json.dumps({"output": str(args.output), "counts": report["counts"],
                      "subtitles": len(report["subtitles"]),
                      "command_samples": report.get("command_samples", [])}, indent=2))


if __name__ == "__main__":
    main()
