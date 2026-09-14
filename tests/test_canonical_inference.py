from __future__ import annotations

from types import SimpleNamespace

from src.doubles.battle import canonical_inference as module


def test_sole_showdown_struggle_is_submitted_instead_of_pass(monkeypatch) -> None:
    blizzard = SimpleNamespace(id="blizzard")
    struggle = SimpleNamespace(id="struggle")
    active = SimpleNamespace(moves={"blizzard": blizzard})
    battle = SimpleNamespace(
        active_pokemon=[active, None],
        available_moves=[[struggle], []],
    )
    created_from = []

    def create_order(move, **_kwargs):
        created_from.append(move)
        return SimpleNamespace(order=move)

    monkeypatch.setattr(
        module.Player,
        "create_order",
        staticmethod(create_order),
    )
    monkeypatch.setattr(module, "_order_in_valid_set", lambda *_args: True)

    order = module.canonical_index_to_single_order(battle, 0, 9)

    assert created_from == [struggle]
    assert order.order is struggle
