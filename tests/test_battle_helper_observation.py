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
    frozen.unfreeze()
    assert not frozen.health().stale
