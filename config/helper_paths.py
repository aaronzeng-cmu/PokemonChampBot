"""Portable helper paths, without importing training or UI configuration."""
from __future__ import annotations

import os
from pathlib import Path
import sys

from config.regulation import REGULATION


def standalone() -> bool:
    return bool(getattr(sys, "frozen", False)) or os.environ.get("BATTLE_HELPER_STANDALONE") == "1"


def resource_root() -> Path:
    return Path(os.environ.get("BATTLE_HELPER_RESOURCES") or getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))


def user_root() -> Path:
    override = os.environ.get("BATTLE_HELPER_HOME")
    if override:
        return Path(override).expanduser().resolve()
    return Path(os.environ.get("LOCALAPPDATA") or Path.home() / ".local" / "share") / "PokemonChampHelper"


def working_root() -> Path:
    return user_root() if standalone() else resource_root()


def reader_tool_dir() -> Path:
    """Pinned reader tooling (scripts/setup_direct_reader.ps1) and the device-pulled IL2CPP metadata."""
    if standalone():
        # Portable installs keep metadata where earlier releases wrote it.
        return user_root() / "tmp" / "direct_reader"
    return resource_root() / "vendor" / "direct_reader"


def reader_metadata() -> Path:
    return reader_tool_dir() / "global-metadata.dat"


def observer_binary() -> Path:
    if standalone():
        return resource_root() / "vendor" / "frida-server-17.17.0-android-x86_64"
    return reader_tool_dir() / "frida-server-17.17.0-android-x86_64"


def own_team_file(format_id: str | None = None) -> Path:
    if format_id == REGULATION.singles_format:
        return working_root() / "teams" / "singles_bss_team.txt"
    if format_id not in (None, REGULATION.doubles_format):
        raise ValueError(f"Unsupported own-team format: {format_id}")
    return working_root() / "teams" / "champions_live_team.txt"


def review_table(name: str) -> Path:
    return resource_root() / "src" / "cv_bridge" / "resources" / name
