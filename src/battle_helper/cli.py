#!/usr/bin/env python
"""Run the battle helper over a spec, a replay, or the live tracker feed.

This is the passive companion entry point. It never imports or starts the action
executor, and it does not send input to the game.

Examples::

    conda activate PokemonChampBot

    # one board from a spec document
    python scripts/run_battle_helper.py --spec tests/fixtures/battle_helper/board_grassy_tailwind.json

    # step through a recorded replay
    python scripts/run_battle_helper.py --replay tests/fixtures/battle_helper/replay_three_turns.jsonl

    # machine-readable output for another tool
    python scripts/run_battle_helper.py --spec <file> --json

    # native companion (requires: pip install -r requirements-ui.txt)
    python scripts/run_battle_helper.py --ui --spec tests/fixtures/battle_helper/board_recorded_snow_ninetales.json
    python scripts/run_battle_helper.py --ui --replay tests/fixtures/battle_helper/replay_three_turns.jsonl

    # recorded direct-reader journal (no taps)
    python scripts/run_battle_helper.py --direct-journal logs/direct_reader/SESSION --json
    python scripts/run_battle_helper.py --ui --direct-journal logs/direct_reader/SESSION
    python scripts/run_battle_helper.py --ui --follow-direct-journal logs/direct_reader/SESSION

    # live companion: reuse a running reader, or start a hidden direct reader
    python scripts/run_battle_helper.py --live
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, is_dataclass
from enum import Enum
from pathlib import Path

from config.regulation import REGULATION

from .runtime import HelperRuntimeProfile, STANDARD_PROFILE


def _json_safe(value):
    if is_dataclass(value) and not isinstance(value, type):
        return {key: _json_safe(item) for key, item in asdict(value).items()}
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def build_parser(profile: HelperRuntimeProfile = STANDARD_PROFILE) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=f"{profile.label}\n\n{__doc__}", formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=False)
    source.add_argument("--spec", type=Path, help="a single battle spec JSON document")
    source.add_argument("--replay", type=Path, help="a JSON list or JSON-lines file of specs")
    source.add_argument(
        "--direct-journal",
        type=Path,
        help="replay a Frida events.jsonl or session directory through the helper (no taps)",
    )
    source.add_argument(
        "--follow-direct-journal",
        type=Path,
        help="live-follow a recorder-owned Frida journal (requires --ui; no taps)",
    )
    source.add_argument(
        "--live",
        action="store_true",
        help="open the companion on a live reader session; start a hidden reader if none is running",
    )
    parser.add_argument("--index", type=int, default=0, help="which replay entry to analyse (default: first)")
    parser.add_argument("--format", choices=("auto", "doubles", "singles"), default="auto",
                        help="choose from spec/replay format_id automatically; live direct reader currently supports doubles")
    parser.add_argument("--all", action="store_true", help="analyse every replay entry in order")
    parser.add_argument("--select", default="", help="bundle id to show as the selected candidate")
    parser.add_argument("--no-meta", action="store_true", help="skip the metagame fallback bundles")
    parser.add_argument("--battle-data", type=Path, help="use this local battle-data JSON file instead of the direct cache")
    parser.add_argument("--offline", action="store_true", help="use local metadata only, including during live desktop use")
    from .localization import LANGUAGES
    parser.add_argument("--language", choices=tuple(LANGUAGES),
                        help="helper UI and game text language (default: saved preference, then English)")
    parser.add_argument("--no-teams", action="store_true", help="skip public-team matching entirely")
    parser.add_argument("--json", action="store_true", help="emit the analysis snapshot as JSON")
    parser.add_argument("--strip", action="store_true", help="print only the compact speed strip")
    parser.add_argument("--ui", action="store_true", help="open the native companion panel (requires PySide6)")
    parser.add_argument("--compact", action="store_true", help="also show the compact overlay; requires --ui")
    parser.add_argument("--showdown", type=Path, default=None, help="override the pinned Showdown checkout")
    parser.add_argument(
        "--reader-diagnostics", action="store_true",
        help="with --live, include archive/native-ID/policy-canary sidecars when starting a new reader",
    )
    return parser


def main(argv: list[str] | None = None, *, profile: HelperRuntimeProfile = STANDARD_PROFILE) -> int:
    args = build_parser(profile).parse_args(argv)
    from .localization import saved_language
    language = args.language or saved_language()
    if args.reader_diagnostics and not profile.reader_diagnostics:
        print("error: diagnostic recording belongs to run_battle_helper.py; the lean launcher keeps diagnostics disabled", file=sys.stderr)
        return 2
    if args.live:
        args.ui = True
    if args.reader_diagnostics and not args.live:
        print("error: --reader-diagnostics requires --live", file=sys.stderr)
        return 2
    if args.compact and not args.ui:
        print("error: --compact requires --ui", file=sys.stderr)
        return 2
    if args.ui and (args.json or args.strip or args.all):
        print("error: --ui cannot be combined with --json, --strip, or --all", file=sys.stderr)
        return 2
    if args.follow_direct_journal is not None and not args.ui:
        print("error: --follow-direct-journal requires --ui", file=sys.stderr)
        return 2
    if not args.ui and args.spec is None and args.replay is None and args.direct_journal is None:
        print("error: one of --spec, --replay, --direct-journal, --live, or --ui is required", file=sys.stderr)
        return 2
    from .formats import DOUBLES, format_from_specs
    from .spec import load_spec_sequence
    try:
        if args.spec or args.replay:
            format_id = format_from_specs(load_spec_sequence(args.spec or args.replay), requested=args.format)
        elif args.format == "singles":
            print("error: the direct reader has no validated singles format signal yet; use a singles spec or replay", file=sys.stderr)
            return 2
        else:
            format_id = DOUBLES
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    from src.battle_helper.service import BattleHelperService, HelperConfig

    config = HelperConfig(
        include_meta_fallback=not args.no_meta,
        include_public_teams=not args.no_teams,
        selected_bundle_id=args.select,
    )
    explicit_battle_data = None
    if args.battle_data is not None:
        from .providers.champions_battle_data import load_champions_battle_data
        try:
            explicit_battle_data = load_champions_battle_data(args.battle_data)
            if explicit_battle_data is None or explicit_battle_data.format != ("Singles" if format_id == REGULATION.singles_format else "Doubles"):
                raise ValueError("file is unavailable or belongs to a different format")
        except (OSError, ValueError, TypeError) as exc:
            print(f"error: --battle-data {exc}", file=sys.stderr)
            return 2
    if args.ui:
        from src.battle_helper.ui.app import launch

        return launch(
            spec=args.spec,
            replay=args.replay,
            direct_journal=args.direct_journal,
            follow_direct_journal=args.follow_direct_journal,
            auto_connect=args.live,
            compact=args.compact,
            helper_config=config,
            showdown=args.showdown,
            runtime_profile=profile,
            format_id=format_id,
            battle_data_path=args.battle_data,
            metadata_offline=args.offline,
            language=language,
        )

    from src.battle_helper.dex import DexUnavailable, get_dex
    from src.battle_helper.engine import ChampionsEngine, EngineUnavailable
    from src.battle_helper.observation_adapter import SpecSnapshotSource, replay_source
    from src.battle_helper.render import render_analysis, render_compact_speed_strip
    from src.battle_helper.spec import load_spec
    from src.battle_helper.ui.presentation import analysis_ready, format_hp_only_report

    try:
        dex = get_dex(format_id=format_id)
    except DexUnavailable as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.spec:
        source = SpecSnapshotSource([load_spec(args.spec)], dex, name=f"spec:{args.spec.name}")
    elif args.direct_journal:
        from src.battle_helper.direct_ingress import replay_direct_helper_source

        source = replay_direct_helper_source(args.direct_journal, dex, language=language)
    else:
        source = replay_source(args.replay, dex)
    if not len(source):
        print("error: no specs to analyse", file=sys.stderr)
        return 2

    positions = list(range(len(source)) if args.all else [args.index])
    prepared = []
    for position in positions:
        built = source.seek(position)
        if built is None:
            if args.all:
                print(f"note: skipping unusable helper packet at index {position}", file=sys.stderr)
                continue
            print(f"error: no spec at index {position}", file=sys.stderr)
            return 2
        prepared.append((position, built, source.health()))
    if not prepared:
        print("error: no usable helper packets", file=sys.stderr)
        return 2

    def emit_incomplete(position, built, health) -> None:
        reason = format_hp_only_report(built.snapshot, issues=built.issues, health=health)
        if args.json:
            print(
                json.dumps(
                    {
                        "skipped": "incomplete_board",
                        "sequence": built.snapshot.sequence,
                        "report": reason,
                    },
                    indent=2,
                )
            )
        else:
            if args.all:
                print(f"===== spec {position + 1}/{len(source)} =====")
            print(reason)
            print()

    need_engine = any(
        analysis_ready(built.snapshot, built.issues, health) for _, built, health in prepared
    )
    if not need_engine:
        for position, built, health in prepared:
            for issue in built.issues:
                print(f"note: team import issue: {issue}", file=sys.stderr)
            emit_incomplete(position, built, health)
        return 0

    engine_kwargs = {"showdown_dir": args.showdown} if args.showdown else {}
    try:
        engine = ChampionsEngine(format_id=format_id, **engine_kwargs)
    except EngineUnavailable as orig_exc:
        print(f"error: {orig_exc}", file=sys.stderr)
        return 3

    with BattleHelperService(
        engine=engine, dex=dex, config=config, battle_data=explicit_battle_data
    ) as service:
        for position, built, health in prepared:
            for issue in built.issues:
                print(f"note: team import issue: {issue}", file=sys.stderr)
            if not analysis_ready(built.snapshot, built.issues, health):
                emit_incomplete(position, built, health)
                continue
            analysis = service.analyze(built.snapshot, own_sets=built.own_sets)
            if args.json:
                print(json.dumps(_json_safe(analysis), indent=2))
            elif args.strip:
                print(render_compact_speed_strip(analysis.speed))
            else:
                if args.all:
                    print(f"===== spec {position + 1}/{len(source)} =====")
                print(render_analysis(analysis))
                print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
