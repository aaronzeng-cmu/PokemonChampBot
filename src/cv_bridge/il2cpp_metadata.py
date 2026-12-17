"""Read-only, bounds-checked metadata-v31 index for the Champions spike.

Layout reference: Perfare/Il2CppDumper, Il2Cpp/MetadataClass.cs.
No binary code, string literals, or user data are exported.
"""
from __future__ import annotations

import hashlib
import struct
from pathlib import Path


class Metadata31:
    def __init__(self, data: bytes):
        self.data = data
        if len(data) < 176 or struct.unpack_from("<II", data) != (0xFAB11BAF, 31):
            raise ValueError("Expected IL2CPP metadata version 31")
        self.strings = self.section(2, 1)
        self.methods = self.section(5, 36)
        self.fields = self.section(11, 12)
        self.types = self.section(19, 88)

    def section(self, index: int, stride: int) -> tuple[int, int]:
        offset, size = struct.unpack_from("<II", self.data, 8 + index * 8)
        if offset > len(self.data) or size > len(self.data) - offset or size % stride:
            raise ValueError(f"Invalid metadata section {index}")
        return offset, size

    def string(self, index: int) -> str:
        start, size = self.strings
        if not 0 <= index < size:
            raise ValueError("Metadata string index outside its section")
        end = self.data.find(b"\0", start + index, start + size)
        if end < 0:
            raise ValueError("Unterminated metadata string")
        return self.data[start + index:end].decode("utf-8", errors="strict")

    def selected_types(self, names: set[str], namespaces: set[str] | None = None) -> list[dict]:
        found = []
        for offset in range(self.types[0], sum(self.types), 88):
            words = struct.unpack_from("<16i8H2I", self.data, offset)
            name, namespace = self.string(words[0]), self.string(words[1])
            if name not in names and namespace not in (namespaces or set()):
                continue
            field_start, method_start = words[8:10]
            method_count, _, field_count = words[16:19]
            fields = self.entries(self.fields, 12, field_start, field_count)
            methods = self.entries(self.methods, 36, method_start, method_count)
            found.append({
                "name": name, "namespace": namespace,
                "nameFileOffset": self.strings[0] + words[0],
                "namespaceFileOffset": self.strings[0] + words[1],
                "fields": [{"name": self.string(struct.unpack_from("<I", self.data, p)[0]),
                            "index": i} for i, p in enumerate(fields)],
                "methods": [self.string(struct.unpack_from("<I", self.data, p)[0]) for p in methods],
            })
        return found

    @staticmethod
    def entries(section: tuple[int, int], stride: int, start: int, count: int) -> list[int]:
        if count == 0:
            return []
        if start < 0 or start + count > section[1] // stride:
            raise ValueError("Member range outside metadata section")
        return [section[0] + i * stride for i in range(start, start + count)]


def _prefer_named_type(types: list[dict], name: str, required_field: str) -> list[dict]:
    """Keep one empty-namespace type when duplicates would make JS fail closed."""
    empty = [row for row in types if row["name"] == name and row["namespace"] == ""]
    if len(empty) <= 1:
        return types
    picked = next(
        (
            row for row in empty
            if any(entry["name"] == required_field for entry in row["fields"])
        ),
        None,
    )
    kept = [row for row in types if not (row["name"] == name and row["namespace"] == "")]
    if picked is not None:
        kept.append(picked)
    return kept


def _prefer_battle_team_data(types: list[dict]) -> list[dict]:
    types = _prefer_named_type(types, "TeamData", "_arrayPoke")
    return _prefer_named_type(types, "EffectData", "LifeSpanTurn")


def inspect_metadata(path: Path) -> dict:
    data = path.read_bytes()
    metadata = Metadata31(data)
    types = metadata.selected_types({"String", "TMP_Text", "TextMeshProUGUI",
                "BattleLogContent", "BattleLogView", "BattleLogData", "BattleSequenceMessage",
                "BattleUIManager", "BattleCommandTimer", "BattleSeqMainOptionDataUI",
                "BattleUIHub", "BattleCanvasBase", "BattleTopManager", "BattleMoveBtnManager",
                "BattleUIAnimSequencerModule", "HeadUpDisplayManager", "HeadUpDisplayItem",
                "HeadUpItemBase", "List`1", "Dictionary`2", "MSText", "MSTextInspector", "MSTextInspectorBase",
                "BattleInfomationManager", "BattleInfomationPoke", "BattleInfomationType",
                "ContextMenu",
                "PokeTypeIcon", "ContentSelectModule`1", "BattleInfomationTabSelector",
                "BattleMoveButtonSelector", "BattleTargetUiSelector", "ButtonControllerContext",
                "BattleMoveBtnSelectProcessor", "TargetButtonSelectProcessor", "PokePlateSelectProcessor",
                "TabSelectProcessor", "MegaSelectProcessor", "PokemonData", "MoveSlotData",
                "SelectPosition", "SelectErrorCode", "PokemonStatusCondition", "PokeTypeID",
                "MoveTargets", "EffectData", "InfomationSub", "BattleInfomationItem",
                "BattleInfomationEffectList", "SubAnnounceItem", "SubAnnounceManager",
                "WorldData", "BattleUserData", "EffectManagement", "SideData",
                "TeamData", "PositionData", "BattleLocalUserData", "BattleScene",
                "CmdProductManager", "ViewData", "PokemonGender"},
                namespaces={"PKB.Battle.UserInterface", "PKB.Battle.UserInterface.Button"})
    return {
        "version": 31,
        "sha256": hashlib.sha256(data).hexdigest(),
        "size": len(data),
        "types": _prefer_battle_team_data(types),
    }
