"""Verify ChampionsSlotV2ShadowAdapter across preview, doubles moves/Mega, forced switches, and fail-closed fallbacks."""
from __future__ import annotations

from src.battle_helper.contracts import (
    BattleSnapshot,
    Fact,
    FactLifetime,
    Phase,
    PokemonState,
    Provenance,
    RevealedMove,
)
from src.battle_helper.dex import get_dex
from src.battle_helper.stats import HpObservation
from src.doubles.selfplay.champions_shadow_adapter import ChampionsSlotV2ShadowAdapter


def _fact(val, prov=Provenance.OBSERVED):
    return Fact(value=val, known=True, provenance=prov, lifetime=FactLifetime.SNAPSHOT)


def _mon(eid, side, species, *, slot=None, hp=150, max_hp=150, moves=(), mega_capable=False, fainted=False):
    return PokemonState(
        entity_id=eid,
        side=side,
        slot=slot,
        species=_fact(species),
        hp=_fact(HpObservation(current=hp, maximum=max_hp, percent=int(round(100.0 * hp / max_hp)), fainted=fainted)),
        fainted=_fact(fainted),
        mega_capable=_fact(mega_capable),
        revealed_moves=tuple(RevealedMove(move_id=m, provenance=Provenance.OWN_TEAM_PROFILE) for m in moves),
    )


def test_champions_shadow_adapter_phases_and_fallbacks():
    adapter = ChampionsSlotV2ShadowAdapter(dex=get_dex(), greedy=True)

    # 1. Team preview -> legal 4-Pokemon bring order.
    prev = BattleSnapshot(
        sequence=1,
        format_id='gen9championsvgc2026regmc',
        phase=Phase.TEAM_PREVIEW,
        preview_roster={
            'us': ('Garchomp', 'Incineroar', 'Flutter Mane', 'Amoonguss', 'Pelipper', 'Gholdengo'),
            'them': ('Charizard', 'Rillaboom', 'Urshifu', 'Tornadus', 'Clefairy', 'Kingambit'),
        },
    )
    r_prev = adapter.recommend(prev)
    assert r_prev.fallback_reason is None and r_prev.command is not None and r_prev.command.startswith('team ')

    # 2. Doubles move phase with Mega-capable active and bench switches.
    u0 = _mon('u0', 'us', 'Garchomp', slot='A', moves=('earthquake', 'dragonclaw', 'protect', 'stompingtantrum'), mega_capable=True)
    u1 = _mon('u1', 'us', 'Incineroar', slot='B', moves=('fakeout', 'flareblitz', 'partingshot', 'knockoff'))
    u2 = _mon('u2', 'us', 'Amoonguss', moves=('spore', 'ragepowder', 'pollenpuff', 'protect'))
    u3 = _mon('u3', 'us', 'Pelipper', moves=('hurricane', 'weatherball', 'tailwind', 'protect'))
    f0 = _mon('f0', 'them', 'Rillaboom', slot='A', hp=100, max_hp=100)
    f1 = _mon('f1', 'them', 'Tornadus', slot='B', hp=100, max_hp=100)
    move_snap = BattleSnapshot(
        sequence=10,
        turn=_fact(2),
        format_id='gen9championsvgc2026regmc',
        phase=Phase.TURN_DECISION,
        mons={m.entity_id: m for m in (u0, u1, u2, u3, f0, f1)},
        actives={('us', 'A'): 'u0', ('us', 'B'): 'u1', ('them', 'A'): 'f0', ('them', 'B'): 'f1'},
    )
    r_move = adapter.recommend(move_snap)
    assert r_move.fallback_reason is None and r_move.command is not None and ', ' in r_move.command

    # 3. Forced replacement (slot A fainted -> must switch in bench mon).
    u0_fnt = _mon('u0', 'us', 'Garchomp', slot='A', hp=0, max_hp=150, moves=('earthquake',), fainted=True)
    fs_snap = BattleSnapshot(
        sequence=20,
        turn=_fact(3),
        format_id='gen9championsvgc2026regmc',
        phase=Phase.FORCE_SWITCH,
        replacement_slots=('A',),
        mons={m.entity_id: m for m in (u0_fnt, u1, u2, u3, f0, f1)},
        actives={('us', 'A'): 'u0', ('us', 'B'): 'u1', ('them', 'A'): 'f0', ('them', 'B'): 'f1'},
    )
    r_fs = adapter.recommend(fs_snap)
    assert r_fs.fallback_reason is None and r_fs.command is not None and 'switch ' in r_fs.command

    # 4. Fail-closed on non-decision phase and singles format.
    anim_snap = BattleSnapshot(sequence=30, phase=Phase.ANIMATION)
    r_anim = adapter.recommend(anim_snap)
    assert r_anim.command is None and r_anim.fallback_reason == 'non_decision_phase:animation'

    singles_snap = BattleSnapshot(sequence=31, format_id='champions_singles', phase=Phase.TURN_DECISION)
    r_singles = adapter.recommend(singles_snap)
    assert r_singles.command is None and r_singles.fallback_reason == 'unsupported_format_singles'
