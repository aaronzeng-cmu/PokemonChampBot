"""Synthetic direct-reader UI packets shared by helper and reader tests."""


def _packet(*, sequence: int, source_time_ns: int, hp=None, phase: str = "target") -> dict:
    names = ["Vanilluxe", "Farigiraf", "Camerupt", "Staraptor", "Kingambit", "Blastoise"]
    max_hp = [178, 195, 177, 192, 207, 186]
    hp = hp or tuple(max_hp)
    objects = tuple(f"0x{100 + index:x}" for index in range(6))
    native = []
    for index in range(6):
        native.append({
            "object": objects[index],
            "identity": {
                "pokemon_object": objects[index],
                "name": names[index],
                "team_index": index,
                "side": "player",
                "basis": "test_group_index",
                "battle_slot": None,
            },
            "current": {
                "hp": hp[index],
                "max_hp": max_hp[index],
                "fainting": hp[index] == 0,
                "status": "none",
                "status_code_candidate": 0,
                "status_mapping_basis": "screen_reviewed_native_no_status",
                "status_enum_complete": False,
                "mega_mode": False,
                "types": ["ice"],
                "stat_stages": {
                    "attack": 0, "defense": 0, "special_attack": 0,
                    "special_defense": 0, "speed": 0, "accuracy": 0, "evasion": 0,
                },
            },
        })
    active_rows = {
        slot: {
            "pokemon_object": objects[index],
            "name": names[index],
            "team_index": index,
            "side": "player",
            "battle_slot": slot,
        }
        for slot, index in zip(("a", "b"), (0, 1))
    }
    if phase == "target":
        native[0]["identity"]["battle_slot"] = "a"
        native[1]["identity"]["battle_slot"] = "b"
    return {
        "sequence": sequence,
        "host_monotonic_ns": source_time_ns,
        "source_times_ns": {"ui": source_time_ns},
        "scene_generation": 0,
        "integrity_failed": False,
        "ui": {
            "snapshot_root": "0x100",
            "truncated": False,
            "payload_form": "observation",
            "native_pokemon": native,
            "target_selection": {"active_player_slots": active_rows} if phase == "target" else None,
            "moves": [],
            "command_phase_candidate": phase,
        },
    }
