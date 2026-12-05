"""Read-only snapshot sources.

Two things matter here. First, the existing tracker's documented placeholders —
opposing HP scaled to ``max_hp = 100``, benched Pokémon filled in at full health,
an unmaintained turn counter — must arrive as unknowns and blockers, not as
calculator inputs. Second, the direct-reader adapter must fail closed on stale,
regressed or integrity-lost packets, because the migration that feeds it is still
non-authoritative.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from src.battle_helper.dex import DexUnavailable, get_dex
from src.battle_helper.observation_adapter import (
    DirectStreamSnapshotAdapter,
    FrozenSource,
    SpecSnapshotSource,
    TrackerSnapshotAdapter,
    replay_source,
    snapshot_or_none,
)
from src.battle_helper.spec import parse_team_paste

FIXTURES = Path(__file__).parent / "fixtures" / "battle_helper"

OUR_PASTE = """Kingambit @ Chople Berry
Ability: Defiant
Level: 50
EVs: 32 HP / 32 Atk / 1 SpD
Adamant Nature
- Kowtow Cleave
- Low Kick
- Sucker Punch
- Protect

Whimsicott @ Focus Sash
Ability: Prankster
Level: 50
EVs: 16 HP / 8 Def / 10 SpA / 32 Spe
Timid Nature
- Tailwind
- Moonblast
- Encore
- Helping Hand
"""


@pytest.fixture(scope="module")
def dex():
    try:
        return get_dex()
    except DexUnavailable as exc:
        pytest.skip(str(exc))


# --- fakes matching the real tracker structures -----------------------------


@dataclass
class FakeField:
    weather: str = ""
    terrain: str = ""
    trick_room: int = 0
    tailwind_p1: int = 0
    tailwind_p2: int = 0
    reflect_p1: int = 0
    reflect_p2: int = 0
    light_screen_p1: int = 0
    light_screen_p2: int = 0
    aurora_veil_p1: int = 0
    aurora_veil_p2: int = 0
    safeguard_p1: int = 0
    safeguard_p2: int = 0
    toxic_spikes_p1: int = 0
    toxic_spikes_p2: int = 0


@dataclass
class FakeMon:
    species: str = ""
    hp: int = 0
    max_hp: int = 0
    status: str = ""
    boosts: dict = field(default_factory=dict)
    volatiles: set = field(default_factory=set)
    ability: str = ""
    item: str = ""
    moves: list = field(default_factory=list)
    mega: bool = False
    fainted: bool = False
    active: bool = True
    item_revealed: bool = False
    ability_revealed: bool = False


@dataclass
class FakeState:
    mons: dict = field(default_factory=dict)
    field: FakeField = field(default_factory=FakeField)
    turn: int = 0


class FakeTracker:
    def __init__(self, state: FakeState, *, ui_state: str = "TURN_DECISION", player_side: str = "p1"):
        self._state = state
        self.last_ui_state = ui_state
        self.player_side = player_side
        self.enemy_species = ["Rillaboom", "Sneasler"]
        self.brought_ally = ["Kingambit", "Whimsicott"]

    def to_battle_log_state(self) -> FakeState:
        return self._state


def tracker_state() -> FakeState:
    return FakeState(
        mons={
            "p1a": FakeMon(
                species="Kingambit",
                hp=168,
                max_hp=207,
                boosts={"atk": 1},
                ability="Defiant",
                item="Chople Berry",
                moves=["Kowtow Cleave", "Low Kick", "Sucker Punch", "Protect"],
            ),
            "p1b": FakeMon(
                species="Whimsicott",
                hp=151,
                max_hp=151,
                ability="Prankster",
                item="Focus Sash",
                moves=["Tailwind", "Moonblast", "Encore", "Helping Hand"],
            ),
            # Opposing HP arrives as a percentage scaled to max_hp = 100.
            "p2a": FakeMon(species="Rillaboom", hp=74, max_hp=100, moves=["Grassy Glide"], ability="Grassy Surge", ability_revealed=True),
            "p2b": FakeMon(species="Sneasler", hp=100, max_hp=100, item="Focus Sash", moves=["Close Combat"]),
        },
        field=FakeField(terrain="grassyterrain", tailwind_p1=3, trick_room=0),
        turn=0,
    )


@pytest.fixture()
def adapter(dex):
    members, _ = parse_team_paste(OUR_PASTE)
    return TrackerSnapshotAdapter(FakeTracker(tracker_state()), dex, members=members)


def test_tracker_hp_placeholder_becomes_a_percentage_not_a_maximum(adapter):
    built = adapter.latest()
    assert built is not None
    theirs = built.snapshot.active("them", "A")
    assert theirs is not None
    observation = theirs.hp.value
    assert observation is not None
    assert observation.percent == 74
    assert observation.maximum is None, "max_hp=100 is a placeholder, not a real maximum"
    assert theirs.hp_interval(None) is None


def test_tracker_our_hp_stays_exact(adapter):
    built = adapter.latest()
    assert built is not None
    ours = built.snapshot.active("us", "A")
    assert ours is not None
    observation = ours.hp.value
    assert observation is not None and observation.is_exact
    assert observation.current == 168 and observation.maximum == 207


def test_tracker_unrevealed_item_stays_unknown(adapter):
    built = adapter.latest()
    assert built is not None
    sneasler = built.snapshot.active("them", "B")
    rillaboom = built.snapshot.active("them", "A")
    assert sneasler is not None and rillaboom is not None
    # The fake tracker holds an item string for Sneasler but never revealed it.
    assert not sneasler.item.known
    assert rillaboom.ability.known and rillaboom.ability.value == "Grassy Surge"
    assert not rillaboom.item.known


def test_tracker_missing_turn_counter_is_a_blocker(adapter):
    built = adapter.latest()
    assert built is not None
    assert not built.snapshot.turn.known
    assert "turn_counter_unavailable" in built.snapshot.coverage.blockers
    assert not built.snapshot.coverage.complete


def test_tracker_unknown_species_slot_is_dropped_with_a_blocker(dex):
    state = tracker_state()
    state.mons["p2b"].species = "unknown"
    members, _ = parse_team_paste(OUR_PASTE)
    adapter = TrackerSnapshotAdapter(FakeTracker(state), dex, members=members)
    built = adapter.latest()
    assert built is not None
    assert built.snapshot.active("them", "B") is None
    assert any(blocker.startswith("species_unknown") for blocker in built.snapshot.coverage.blockers)


def test_tracker_reads_field_and_side_conditions(adapter):
    built = adapter.latest()
    assert built is not None
    conditions = built.snapshot.field_conditions
    assert conditions.terrain is not None and conditions.terrain.effect_id == "grassyterrain"
    tailwind = conditions.side_effect("us", "tailwind")
    assert tailwind is not None and tailwind.remaining_turns == 3
    assert conditions.trick_room is None


def test_tracker_adapter_never_writes_to_the_tracker(dex):
    class Guard(FakeTracker):
        def update_from_perception(self, *args, **kwargs):  # pragma: no cover
            raise AssertionError("the helper must not update the tracker")

        def update_turn(self, *args, **kwargs):  # pragma: no cover
            raise AssertionError("the helper must not update the tracker")

    members, _ = parse_team_paste(OUR_PASTE)
    adapter = TrackerSnapshotAdapter(Guard(tracker_state()), dex, members=members)
    assert adapter.latest() is not None
    assert adapter.health().connected


def test_tracker_read_failure_is_reported_not_raised(dex):
    class Broken:
        last_ui_state = "TURN_DECISION"
        player_side = "p1"

        def to_battle_log_state(self):
            raise RuntimeError("feed dropped")

    adapter = TrackerSnapshotAdapter(Broken(), dex)
    assert adapter.latest() is None
    health = adapter.health()
    assert not health.connected
    assert "feed dropped" in health.detail


# --- direct reader stream ---------------------------------------------------


def direct_packet(**overrides: Any) -> dict:
    packet = {
        "schema_version": 1,
        "sequence": 10,
        "lifecycle_epoch": 2,
        "source_time_ns": 1_000_000_000,
        "integrity_failed": False,
        "blockers": ["visibility_unverified"],
        "state_authority": False,
        "battle_identity": "abc123",
        "phase": "TURN_DECISION",
        "turn": 4,
        "actives": {
            "us": {"A": {"species": "Kingambit", "hp": 168, "max_hp": 207}},
            "them": {"A": {"species": "Rillaboom", "hp_percent": 74}},
        },
        "field": {"terrain": {"id": "grassyterrain", "turns": 3}},
        "preview": {"them": ["Rillaboom", "Sneasler"]},
    }
    packet.update(overrides)
    return packet


def make_direct(dex, packets, *, now=1_000_500_000, **kwargs):
    queue = list(packets)
    clock = lambda: now
    return DirectStreamSnapshotAdapter(lambda: queue.pop(0) if queue else None, dex, clock=clock, **kwargs)


def test_direct_stream_accepts_a_fresh_packet(dex):
    adapter = make_direct(dex, [direct_packet()])
    built = adapter.latest()
    assert built is not None
    assert built.snapshot.battle_id == "abc123"
    assert built.snapshot.sequence == 10
    assert built.snapshot.lifecycle_epoch == 2
    assert built.snapshot.turn.known and built.snapshot.turn.value == 4
    health = adapter.health()
    assert health.connected
    # Shadow-only feeds must never look validated.
    assert "state_authority_not_granted" in health.blockers


def test_direct_stream_rejects_integrity_loss(dex):
    adapter = make_direct(dex, [direct_packet(integrity_failed=True)])
    assert adapter.latest() is None
    health = adapter.health()
    assert not health.integrity_ok
    assert "integrity" in health.detail


def test_direct_stream_rejects_a_stale_packet(dex):
    adapter = make_direct(dex, [direct_packet()], now=1_000_000_000 + 10_000_000_000)
    assert adapter.latest() is None
    assert "old" in adapter.health().detail


def test_direct_stream_rejects_a_replayed_sequence(dex):
    adapter = make_direct(dex, [direct_packet(sequence=10), direct_packet(sequence=10)])
    assert adapter.latest() is not None
    assert adapter.latest() is None
    assert "not newer" in adapter.health().detail


def test_direct_stream_rejects_a_regressed_lifecycle_epoch(dex):
    adapter = make_direct(dex, [direct_packet(lifecycle_epoch=3), direct_packet(lifecycle_epoch=2, sequence=11)])
    assert adapter.latest() is not None
    assert adapter.latest() is None
    assert "epoch regressed" in adapter.health().detail


def test_direct_stream_requires_a_sequence(dex):
    packet = direct_packet()
    packet.pop("sequence")
    adapter = make_direct(dex, [packet])
    assert adapter.latest() is None
    assert "no sequence" in adapter.health().detail


def test_direct_stream_rejects_an_unsupported_schema(dex):
    adapter = make_direct(dex, [direct_packet(schema_version=99)])
    assert adapter.latest() is None
    assert "schema_version" in adapter.health().detail


def test_direct_stream_can_require_state_authority(dex):
    adapter = make_direct(dex, [direct_packet()], require_state_authority=True)
    assert adapter.latest() is None
    assert "authority" in adapter.health().detail


def test_direct_stream_lower_sequence_after_new_epoch_is_accepted(dex):
    """A reset epoch restarts sequencing, so a lower number is legitimate."""
    adapter = make_direct(
        dex, [direct_packet(sequence=10, lifecycle_epoch=2), direct_packet(sequence=1, lifecycle_epoch=3)]
    )
    assert adapter.latest() is not None
    second = adapter.latest()
    assert second is not None and second.snapshot.lifecycle_epoch == 3


def test_direct_stream_rejects_missing_source_time_ns(dex):
    packet = direct_packet()
    packet.pop("source_time_ns")
    adapter = make_direct(dex, [packet])
    assert adapter.latest() is None
    assert "source_time_ns" in adapter.health().detail


def test_direct_stream_rejects_ocr_direct_conflict(dex):
    adapter = make_direct(dex, [direct_packet(blockers=["ocr_direct_conflict"])])
    assert adapter.latest() is None
    assert "fail-closed" in adapter.health().detail


def test_direct_stream_keeps_board_on_stale_active_faint(dex):
    adapter = make_direct(dex, [direct_packet(blockers=["stale_active_faint:a"])])
    built = adapter.latest()
    assert built is not None
    assert built.snapshot.active("us", "A") is not None
    assert any(str(code).startswith("stale_active_faint") for code in built.snapshot.coverage.blockers)
    assert adapter.health().connected is True


def test_direct_stream_rejects_clone_invalidated(dex):
    adapter = make_direct(dex, [direct_packet(blockers=["clone_invalidated"], integrity_failed=True)])
    assert adapter.latest() is None
    assert adapter.health().integrity_ok is False


def test_direct_stream_keeps_hp_when_world_unavailable(dex):
    from src.battle_helper.ui.presentation import build_presentation

    adapter = make_direct(dex, [direct_packet(blockers=["world_graph_unavailable"])])
    built = adapter.latest()
    assert built is not None
    assert built.snapshot.active("us", "A") is not None
    assert built.snapshot.field_conditions.weather is None or not built.snapshot.field_conditions.weather.active
    assert "world_graph_unavailable" in built.snapshot.coverage.blockers
    health = adapter.health()
    assert health.connected
    assert health.detail == "world data pending"
    presentation = build_presentation(
        snapshot=built.snapshot,
        source_health=health,
        source_kind="live",
        source_name="direct_reader",
    )
    assert presentation.world_pending is True
    assert presentation.chips_us
    assert presentation.conditions == ()
    assert presentation.damage_by_attacker == {}
    assert "World data pending" in presentation.footer_left


def test_direct_stream_honors_world_pending_flag_without_blocker(dex):
    from src.battle_helper.ui.presentation import analysis_ready, build_presentation

    packet = direct_packet(
        world_pending=True,
        blockers=["visibility_unverified"],
        fail_closed=["world_graph_unavailable"],
        field={"terrain": {"id": "grassyterrain"}, "them_side": {"tailwind": 4}},
    )
    adapter = make_direct(dex, [packet])
    built = adapter.latest()
    assert built is not None
    assert "world_data_pending" in built.snapshot.coverage.fields_missing
    assert built.snapshot.field_conditions.terrain is None or not built.snapshot.field_conditions.terrain.active
    assert analysis_ready(built.snapshot) is False
    presentation = build_presentation(snapshot=built.snapshot, source_kind="live")
    assert presentation.world_pending is True
    assert presentation.advice_blocked is True


def test_direct_stream_partial_world_keeps_global_field(dex):
    from src.battle_helper.ui.presentation import build_presentation

    packet = direct_packet(
        world_pending=True,
        world_partial=True,
        blockers=["world_graph_unavailable"],
        field={"terrain": {"id": "grassyterrain"}, "them_side": {"tailwind": 4}},
    )
    adapter = make_direct(dex, [packet])
    built = adapter.latest()
    assert built is not None
    assert built.snapshot.field_conditions.terrain is not None
    assert built.snapshot.field_conditions.terrain.active
    them_effects = built.snapshot.field_conditions.side_conditions.get("them") or ()
    assert not any(getattr(effect, "effect_id", "") == "tailwind" for effect in them_effects)
    presentation = build_presentation(snapshot=built.snapshot, source_kind="live")
    assert presentation.world_pending is True
    assert presentation.conditions
    assert presentation.damage_by_attacker == {}


def test_direct_stream_does_not_invent_opponents_from_preview(dex):
    from src.battle_helper.ui.presentation import analysis_ready, build_presentation

    packet = direct_packet(
        actives={"us": {"A": {"species": "Kingambit", "hp": 168, "max_hp": 207}}, "them": {}},
        preview={"them": ["Rillaboom", "Sneasler"]},
    )
    adapter = make_direct(dex, [packet])
    built = adapter.latest()
    assert built is not None
    assert built.snapshot.actives_for("them") == ()
    assert built.snapshot.preview_roster.get("them") == ()
    assert analysis_ready(built.snapshot) is False
    presentation = build_presentation(snapshot=built.snapshot, source_kind="live", source_name="direct_reader")
    assert presentation.opponents_unobserved is True
    assert presentation.advice_blocked is True
    assert presentation.chips_them == ()
    assert presentation.damage_by_attacker == {}
    assert "not observed" in presentation.footer_left.lower()


def test_direct_stream_keeps_empty_world_pending_snapshot(dex):
    packet = direct_packet(
        actives={"us": {}, "them": {}},
        blockers=["world_graph_unavailable"],
        world_pending=True,
        field={},
    )
    adapter = make_direct(dex, [packet])
    built = adapter.latest()
    assert built is not None
    assert built.snapshot.actives_for("us") == ()
    assert adapter.health().detail == "world data pending"


def test_direct_stream_keeps_empty_snapshot_after_world_lock(dex):
    packet = direct_packet(
        actives={"us": {}, "them": {}},
        blockers=["complete_player_roster_unavailable", "stable_battle_slot_mapping_unavailable"],
        field={},
    )
    adapter = make_direct(dex, [packet])
    built = adapter.latest()
    assert built is not None
    assert built.snapshot.actives_for("us") == ()
    assert built.snapshot.actives_for("them") == ()
    assert "player_slots_unresolved" in built.snapshot.coverage.fields_missing
    assert adapter.health().detail == "accepted"


def test_direct_stream_shows_unslotted_hp_from_unique_live_team(dex, tmp_path):
    from src.battle_helper.ui.presentation import build_presentation

    team_file = tmp_path / "known-team.txt"
    team_file.write_text("Metagross @ Metagrossite\nEVs: 24 HP / 15 Atk / 27 Spe\n"
                         "Adamant Nature\n- Iron Head\n\n"
                         "Sneasler @ White Herb\nEVs: 18 HP / 25 Atk / 4 Def / 1 SpD / 18 Spe\n"
                         "Adamant Nature\n- Close Combat\n", encoding="utf-8")
    packet = direct_packet(
        actives={"us": {}, "them": {}},
        observed_player=[
            {"species": "", "hp": 179, "max_hp": 179, "fainted": False, "types": ["Steel", "Psychic"]},
            {"species": "", "hp": 173, "max_hp": 173, "fainted": False, "types": ["Fighting", "Poison"]},
        ],
        blockers=["complete_player_roster_unavailable", "stable_battle_slot_mapping_unavailable"],
        field={},
    )
    adapter = make_direct(dex, [packet], own_team_file=team_file)
    built = adapter.latest()
    assert built is not None
    assert built.snapshot.actives_for("us") == ()
    unslotted = [mon for mon in built.snapshot.mons.values() if mon.entity_id.startswith("us:unslotted:")]
    names = {str(mon.species.value or "").lower() for mon in unslotted}
    assert "metagross" in names
    assert "sneasler" in names
    presentation = build_presentation(snapshot=built.snapshot, source_kind="live", source_name="direct_reader")
    assert presentation.player_unresolved is True
    assert presentation.advice_blocked is True
    labels = {chip.form_label.lower() for chip in presentation.chips_us}
    assert any("metagross" in label for label in labels)
    assert any("sneasler" in label for label in labels)
    assert all(chip.slot is None for chip in presentation.chips_us)
    assert "Player field slots unresolved" in presentation.footer_left
    assert "not observed" in presentation.footer_left.lower()


def test_direct_stream_slots_player_ab_from_world_without_enabling_advice(dex):
    from src.battle_helper.ui.presentation import analysis_ready, build_presentation

    packet = direct_packet(
        actives={"us": {}, "them": {}},
        world_player_slots={
            "A": {"species": "Milotic", "hp": 202, "max_hp": 202, "fainted": False, "types": ["Water"]},
            "B": {"species": "Raichu", "hp": 160, "max_hp": 160, "fainted": False, "types": ["Electric"]},
        },
        observed_opponent=[
            {
                "species": "Metagross",
                "label": "Metagross",
                "hp_percent": 100,
                "types": ["steel", "psychic"],
                "ability": "Clear Body",
                "item": "Metagrossite",
            },
            {"species": "Sneasler", "label": "Sneasler", "hp_percent": 74},
        ],
        blockers=["complete_player_roster_unavailable", "stable_battle_slot_mapping_unavailable"],
        field={},
    )
    adapter = make_direct(dex, [packet])
    built = adapter.latest()
    assert built is not None
    us = built.snapshot.actives_for("us")
    assert [str(mon.species.value) for mon in us] == ["Milotic", "Raichu"]
    assert [mon.slot for mon in us] == ["A", "B"]
    assert built.snapshot.actives_for("them") == ()
    assert "player_slots_unresolved" not in built.snapshot.coverage.fields_missing
    them = [mon for mon in built.snapshot.mons.values() if mon.entity_id.startswith("them:unslotted:")]
    assert [str(mon.species.value) for mon in them] == ["Metagross", "Sneasler"]
    assert all(mon.slot is None for mon in them)
    assert them[0].item.known and them[0].item.value == "Metagrossite"
    assert analysis_ready(built.snapshot) is False
    presentation = build_presentation(snapshot=built.snapshot, source_kind="live", source_name="direct_reader")
    assert presentation.player_unresolved is False
    assert presentation.opponents_unobserved is True
    assert presentation.advice_blocked is True
    assert [chip.slot for chip in presentation.chips_us] == ["A", "B"]
    assert [chip.form_label for chip in presentation.chips_them] == ["Metagross", "Sneasler"]
    assert all(chip.slot is None for chip in presentation.chips_them)
    assert "Opponent field slots unresolved" in presentation.footer_left
    assert presentation.damage_by_attacker == {}


def test_direct_stream_slots_opponent_ab_from_text(dex):
    from src.battle_helper.dex import to_id
    from src.battle_helper.ui.presentation import analysis_ready, build_presentation

    packet = direct_packet(
        actives={"us": {}, "them": {}},
        world_player_slots={
            "A": {"species": "Milotic", "hp": 202, "max_hp": 202, "fainted": False, "types": ["Water"]},
            "B": {"species": "Raichu", "hp": 160, "max_hp": 160, "fainted": False, "types": ["Electric"]},
        },
        text_opponent_slots={
            "A": {
                "species": "Pelipper",
                "label": "Pelipper",
                "hp_percent": 100,
                "types": ["water", "flying"],
                "ability": "Drizzle",
            },
            "B": {
                "species": "Swampert",
                "label": "Mega Swampert",
                "current_species": "swampertmega",
                "mega": True,
                "hp_percent": 64,
            },
        },
        blockers=["complete_player_roster_unavailable", "stable_battle_slot_mapping_unavailable"],
        field={},
    )
    adapter = make_direct(dex, [packet])
    built = adapter.latest()
    assert built is not None
    them = built.snapshot.actives_for("them")
    assert [to_id(mon.species.value) for mon in them] == ["pelipper", "swampertmega"]
    assert [mon.slot for mon in them] == ["A", "B"]
    assert analysis_ready(built.snapshot) is True
    presentation = build_presentation(snapshot=built.snapshot, source_kind="live", source_name="direct_reader")
    assert presentation.opponents_unobserved is False
    assert presentation.advice_blocked is False
    assert [chip.slot for chip in presentation.chips_them] == ["A", "B"]
    assert "Opponent field slots unresolved" not in presentation.footer_left


def test_direct_stream_applies_unburden_after_opponent_psychic_seed(dex):
    from src.battle_helper.dex import to_id

    packet = direct_packet(
        actives={"us": {}, "them": {}},
        world_player_slots={
            "A": {
                "species": "Basculegion-M",
                "hp": 195,
                "max_hp": 195,
                "fainted": False,
                "types": ["Water", "Ghost"],
            },
            "B": {"species": "Raichu", "hp": 160, "max_hp": 160, "fainted": False, "types": ["Electric"]},
        },
        text_opponent_slots={
            "A": {
                "species": "Indeedee",
                "label": "Indeedee",
                "hp_percent": 100,
                "ability": "psychicsurge",
            },
            "B": {
                "species": "Sneasler",
                "label": "Sneasler",
                "hp_percent": 100,
                "item_absent": True,
                "ability": "unburden",
                "volatiles": ["unburden"],
                "revealed_items": ["psychicseed"],
            },
        },
        field={"terrain": {"id": "psychicterrain"}},
        blockers=["complete_player_roster_unavailable", "stable_battle_slot_mapping_unavailable"],
    )
    adapter = make_direct(dex, [packet], attach_default_own_team=True)
    built = adapter.latest()
    assert built is not None
    sneasler = built.snapshot.active("them", "B")
    assert sneasler is not None
    assert "item_absent" in sneasler.notes
    assert sneasler.item.known and sneasler.item.value == ""
    assert to_id(sneasler.ability.value or "") == "unburden"
    assert "unburden" in (sneasler.volatiles.value or ())


def test_direct_stream_world_slots_do_not_clear_field_for_world_blocker(dex):
    packet = direct_packet(
        actives={"us": {}, "them": {}},
        world_pending=False,
        blockers=["world_graph_unavailable"],
        world_player_slots={
            "A": {"species": "Milotic", "hp": 202, "max_hp": 202, "fainted": False, "types": ["Water"]},
            "B": {"species": "Raichu", "hp": 160, "max_hp": 160, "fainted": False, "types": ["Electric"]},
        },
        text_opponent_slots={
            "A": {"species": "Pelipper", "label": "Pelipper", "hp_percent": 100},
            "B": {"species": "Rillaboom", "label": "Rillaboom", "hp_percent": 81},
        },
        field={"terrain": {"id": "grassyterrain"}},
    )
    adapter = make_direct(dex, [packet])
    built = adapter.latest()
    assert built is not None
    assert "world_data_pending" not in built.snapshot.coverage.fields_missing
    terrain = built.snapshot.field_conditions.terrain
    assert terrain is not None
    assert getattr(terrain, "active", True)


def test_direct_stream_does_not_match_opponents_to_live_team(dex):
    packet = direct_packet(
        actives={"us": {}, "them": {}},
        observed_opponent=[{"species": "", "hp_percent": 100, "types": ["Water"]}],
        blockers=["complete_player_roster_unavailable"],
        field={},
    )
    adapter = make_direct(dex, [packet], attach_default_own_team=True)
    built = adapter.latest()
    assert built is not None
    assert [mon for mon in built.snapshot.mons.values() if mon.entity_id.startswith("them:unslotted:")] == []


def test_direct_stream_attaches_default_own_team(dex, tmp_path, monkeypatch):
    from src.battle_helper.observation_adapter import DirectStreamSnapshotAdapter
    from src.battle_helper.own_teams import recent_own_team_pastes

    teams = tmp_path / "teams"
    teams.mkdir()
    (teams / "champions_live_team.txt").write_text(OUR_PASTE, encoding="utf-8")
    monkeypatch.setattr(
        "src.battle_helper.observation_adapter.recent_own_team_pastes",
        lambda **kwargs: recent_own_team_pastes(root=tmp_path, **kwargs),
    )
    queue = [direct_packet()]
    adapter = DirectStreamSnapshotAdapter(
        lambda: queue.pop(0) if queue else None,
        dex,
        clock=lambda: 1_000_500_000,
        attach_default_own_team=True,
    )
    built = adapter.latest()
    assert built is not None
    assert built.members
    assert len(built.members) >= 1


# --- replay and freeze ------------------------------------------------------


def test_replay_source_walks_a_sequence(dex, tmp_path):
    spec = json.loads((FIXTURES / "board_reg_mc_turn4.json").read_text(encoding="utf-8"))
    later = dict(spec, sequence=13, turn=5)
    path = tmp_path / "replay.jsonl"
    path.write_text("\n".join(json.dumps(entry) for entry in (spec, later)), encoding="utf-8")

    source = replay_source(path, dex)
    assert len(source) == 2
    first = source.latest()
    assert first is not None and first.snapshot.sequence == 12
    second = source.advance()
    assert second is not None and second.snapshot.sequence == 13
    assert source.advance() is None
    assert source.seek(0) is not None and source.index == 0


def test_frozen_source_marks_results_as_stale(dex):
    spec = json.loads((FIXTURES / "board_reg_mc_turn4.json").read_text(encoding="utf-8"))
    inner = SpecSnapshotSource([spec], dex)
    frozen = FrozenSource(inner)
    assert snapshot_or_none(frozen) is not None
    frozen.freeze()
    health = frozen.health()
    assert health.stale
    assert "view_frozen" in health.blockers
def test_direct_stream_carries_boosts_ability_and_weather(dex):
    packet = direct_packet(
        actives={
            "us": {
                "A": {"species": "Milotic", "hp": 202, "max_hp": 202, "boosts": {"spa": 1}},
                "B": {"species": "Raichu", "hp": 160, "max_hp": 160},
            },
            "them": {},
        },
        text_opponent_slots={
            "A": {
                "species": "Pelipper",
                "label": "Pelipper",
                "hp_percent": 100,
                "ability": "Drizzle",
            },
            "B": {
                "species": "Incineroar",
                "label": "Incineroar",
                "hp_percent": 81,
                "boosts": {"atk": -1},
                "ability": "intimidate",
            },
        },
        field={"weather": {"id": "raindance", "turns": 4}},
    )
    adapter = make_direct(dex, [packet])
    built = adapter.latest()
    assert built is not None
    us_a = built.snapshot.active("us", "A")
    them_a = built.snapshot.active("them", "A")
    them_b = built.snapshot.active("them", "B")
    assert us_a is not None and us_a.boosts.known and us_a.boosts.value["spa"] == 1
    assert them_a is not None and them_a.ability.known
    assert str(them_a.ability.value).lower() == "drizzle"
    assert them_b is not None and them_b.boosts.value["atk"] == -1
    assert str(them_b.ability.value).lower() == "intimidate"
    weather = built.snapshot.field_conditions.weather
    assert weather is not None and weather.effect_id == "raindance"
    assert weather.remaining_turns == 4


def test_world_slots_win_over_clone_slot_labels(dex):
    packet = direct_packet(
        actives={
            "us": {
                "A": {"species": "Milotic", "hp": 121, "max_hp": 202, "boosts": {"atk": 1}},
                "B": {"species": "Golisopod", "hp": 182, "max_hp": 182, "boosts": {"spe": 2}},
            },
            "them": {},
        },
        world_player_slots={
            "A": {"species": "Milotic", "hp": 145, "max_hp": 202, "fainted": False, "types": ["Water"], "boosts": {"atk": 1, "def": 1}},
            "B": {"species": "Kingambit", "hp": 207, "max_hp": 207, "fainted": False, "types": ["Dark", "Steel"]},
        },
        text_opponent_slots={
            "A": {"species": "Armarouge", "label": "Armarouge", "hp_percent": 80},
            "B": {"species": "Sneasler", "label": "Sneasler", "hp_percent": 100},
        },
        blockers=[],
        field={},
    )
    adapter = make_direct(dex, [packet])
    built = adapter.latest()
    assert built is not None
    us = built.snapshot.actives_for("us")
    assert [str(mon.species.value) for mon in us] == ["Milotic", "Kingambit"]
    kingambit = built.snapshot.active("us", "B")
    assert kingambit is not None
    assert not (kingambit.boosts.known and kingambit.boosts.value and kingambit.boosts.value.get("spe"))


def test_direct_world_types_override_own_team_types_for_libero():
    from config.regulation import REGULATION
    from src.battle_helper.engine.context import ContextBuilder

    dex = get_dex(format_id=REGULATION.singles_format)
    packet = direct_packet(
        format_id=dex.format_id,
        actives={"us": {}, "them": {}},
        world_player_slots={
            "A": {"species": "Cinderace", "hp": 155, "max_hp": 155,
                  "fainted": False, "types": ["Fighting"], "ability": "Libero"},
        },
    )
    built = make_direct(dex, [packet], attach_default_own_team=True).latest()
    assert built is not None
    cinderace = built.snapshot.active("us", "A")
    assert cinderace is not None
    assert cinderace.types.is_factual and cinderace.types.value == ("fighting",)
    assert cinderace.types.provenance.value == "observed"
    entity, _ = ContextBuilder(dex).entity_for_own_mon(cinderace, ability="Libero")
    assert entity.types == ("fighting",)


def test_preview_form_hint_resolves_public_goodra_but_yields_to_battle_evidence(dex):
    base = dict(
        actives={"us": {}, "them": {}},
        text_opponent_slots={
            "A": {"species": "Goodra", "label": "Goodra", "hp_percent": 100},
        },
        preview_forms={"goodra": "goodrahisui"},
    )
    hinted = make_direct(dex, [direct_packet(**base)]).latest()
    assert hinted is not None
    mon = hinted.snapshot.active("them", "A")
    assert mon is not None and mon.species.value == "goodrahisui"


    base["text_opponent_slots"] = {
        "A": {"species": "Goodra", "label": "Goodra", "hp_percent": 100, "ability": "Hydration"},
    }
    contradicted = make_direct(dex, [direct_packet(**base)]).latest()
    assert contradicted is not None
    mon = contradicted.snapshot.active("them", "A")
    assert mon is not None and mon.species.value.lower() == "goodra"

    clone = make_direct(dex, [direct_packet(
        actives={"us": {}, "them": {"A": {"species": "Goodra", "hp_percent": 100}}},
        preview_forms={"goodra": "goodrahisui"},
    )]).latest()
    assert clone is not None
    mon = clone.snapshot.active("them", "A")
    assert mon is not None and mon.species.value == "goodrahisui"


@pytest.mark.parametrize("public_name,exact_form", [
    ("Indeedee", "indeedee"), ("Raichu", "raichu"),
    ("Rotom", "rotomheat"), ("Goodra", "goodrahisui"),
    ("Basculegion", "basculegion"), ("Ninetales", "ninetalesalola"),
])
def test_reviewed_six_slot_preview_forms_reach_helper_board(dex, public_name, exact_form):
    from src.battle_helper.dex import to_id

    fixture = json.loads((Path(__file__).parent / "fixtures/direct_reader/preview_session_20260930_223718_v1.json").read_text())
    packet = direct_packet(
        actives={"us": {}, "them": {"A": {"species": public_name, "hp_percent": 100}}},
        preview_forms=fixture["expected_forms"],
    )
    built = make_direct(dex, [packet]).latest()
    assert built is not None
    mon = built.snapshot.active("them", "A")
    assert mon is not None and to_id(mon.species.value) == exact_form


def test_psychic_terrain_imputes_indeedee_surge(dex):
    packet = direct_packet(
        actives={"us": {}, "them": {}},
        world_player_slots={
            "A": {"species": "Milotic", "hp": 202, "max_hp": 202, "fainted": False, "types": ["Water"]},
            "B": {"species": "Golisopod", "hp": 182, "max_hp": 182, "fainted": False, "types": ["Bug", "Water"]},
        },
        text_opponent_slots={
            "A": {
                "species": "Indeedee", "label": "Indeedee", "hp_percent": 100,
                "native_identity_candidate": {
                    "species_no_candidate": 876,
                    "form_id_candidate": 1,
                    "gender_code_candidate": 1,
                    "is_shiny_candidate": False,
                    "evidence_basis": "subannounceitem_inline_pokemonicon_twice_equal",
                    "semantic_mapping_reviewed": False,
                    "identity_authority": False,
                },
            },
            "B": {"species": "Sneasler", "label": "Sneasler", "hp_percent": 100},
        },
        blockers=[],
        field={"terrain": {"id": "psychicterrain"}},
    )
    adapter = make_direct(dex, [packet])
    built = adapter.latest()
    assert built is not None
    indeedee = built.snapshot.active("them", "A")
    assert indeedee is not None and indeedee.ability.known
    assert "surge" in str(indeedee.ability.value).lower()
    assert indeedee.species_candidates == ("indeedee", "indeedeef")
    assert indeedee.native_identity_candidate is not None
    assert indeedee.native_identity_candidate["species_no_candidate"] == 876
    assert indeedee.native_identity_candidate["identity_authority"] is False


def test_psychic_terrain_imputes_indeedee_female_surge(dex):
    packet = direct_packet(
        actives={"us": {}, "them": {}},
        world_player_slots={
            "A": {"species": "Milotic", "hp": 202, "max_hp": 202, "fainted": False, "types": ["Water"]},
            "B": {"species": "Golisopod", "hp": 182, "max_hp": 182, "fainted": False, "types": ["Bug", "Water"]},
        },
        text_opponent_slots={
            "A": {"species": "indeedeef", "label": "Indeedee", "hp_percent": 100},
            "B": {"species": "Sneasler", "label": "Sneasler", "hp_percent": 100},
        },
        blockers=[],
        field={"terrain": {"id": "psychicterrain"}},
    )
    adapter = make_direct(dex, [packet])
    built = adapter.latest()
    assert built is not None
    indeedee = built.snapshot.active("them", "A")
    assert indeedee is not None and indeedee.ability.known
    assert "surge" in str(indeedee.ability.value).lower()
    assert indeedee.species_candidates == ()


def test_direct_goodra_form_ambiguity_and_hisuian_resolution(dex):
    common = {
        "actives": {"us": {}, "them": {}},
        "world_player_slots": {
            "A": {"species": "Indeedee", "hp": 175, "max_hp": 175},
        },
        "blockers": [],
        "field": {},
    }
    unresolved = direct_packet(
        **common,
        text_opponent_slots={"A": {
            "species": "goodra", "label": "Goodra", "hp_percent": 100,
            "species_candidates": ["goodra", "goodrahisui"],
        }},
    )
    resolved = direct_packet(
        **common,
        text_opponent_slots={"A": {
            "species": "goodrahisui", "label": "Goodra", "hp_percent": 100,
        }},
    )
    for packet, expected_candidates, expected_species, expected_types in (
        (unresolved, ("goodra", "goodrahisui"), "goodra", None),
        (resolved, (), "goodrahisui", ("steel", "dragon")),
    ):
        built = make_direct(dex, [packet]).latest()
        assert built is not None
        mon = built.snapshot.active("them", "A")
        assert mon is not None
        assert mon.species_candidates == expected_candidates
        assert mon.species.value == expected_species
        if expected_types is None:
            assert not mon.types.known
        else:
            assert mon.types.known
            assert {item.lower() for item in mon.types.value} == set(expected_types)


def test_future_stable_forms_are_candidates_without_guessing_native_order(dex):
    from src.core.data.species_forms import public_form_alternatives, resolve_public_form

    ninetales = public_form_alternatives("ninetales", dex=dex)
    assert ninetales == ("ninetales", "ninetalesalola")
    assert resolve_public_form("ninetales", candidate_forms=ninetales) is None
    assert public_form_alternatives("charizard", dex=dex) == ()  # Mega is a battle transformation.

    packet = direct_packet(
        actives={"us": {}, "them": {}},
        world_player_slots={"A": {"species": "Milotic", "hp": 202, "max_hp": 202}},
        text_opponent_slots={"A": {"species": "Ninetales", "label": "Ninetales", "hp_percent": 100}},
        blockers=[], field={},
    )
    built = make_direct(dex, [packet]).latest()
    assert built is not None
    opponent = built.snapshot.active("them", "A")
    assert opponent is not None
    assert opponent.species_candidates == ninetales
    assert not opponent.types.known

    incomplete = direct_packet(
        actives={"us": {}, "them": {}},
        world_player_slots={"A": {"species": "Milotic", "hp": 202, "max_hp": 202}},
        text_opponent_slots={"A": {
            "species": "Ninetales", "label": "Ninetales", "hp_percent": 100,
            "types": ["Ice"],
        }},
        blockers=[], field={},
    )
    partial = make_direct(dex, [incomplete]).latest()
    assert partial is not None
    assert partial.snapshot.active("them", "A").species_candidates == ninetales

    complete = direct_packet(
        actives={"us": {}, "them": {}},
        world_player_slots={"A": {"species": "Milotic", "hp": 202, "max_hp": 202}},
        text_opponent_slots={"A": {
            "species": "Ninetales", "label": "Ninetales", "hp_percent": 100,
            "types": ["Ice", "Fairy"],
        }},
        blockers=[], field={},
    )
    confirmed = make_direct(dex, [complete]).latest()
    assert confirmed is not None
    alolan = confirmed.snapshot.active("them", "A")
    assert alolan is not None
    assert alolan.species.value == "ninetalesalola"
    assert alolan.species_candidates == ()
