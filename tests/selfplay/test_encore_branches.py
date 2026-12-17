import json
import random
from collections import Counter

import numpy as np
import pikapro.rl as rl
import pytest
import torch

from scripts.compare_encore_branches import comparisons
from scripts.encore_branches import (FORMAT, MODES, alternatives, decisions, eligible, families, rollout, roots, start)
from scripts.train_encore_branches import kl, splits, targets
from src.doubles.selfplay.md_channel_session import champions_vgc_columns
from src.doubles.selfplay.native_slot_policy import SlotObservation


class FirstLegal(torch.nn.Module):
    """Deterministic and independent of any saved model."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(()))
        self.layout = SlotObservation.from_columns(champions_vgc_columns()).configured({"status_version": 1})

    def forward(self, obs, mask):
        return (torch.zeros_like(mask, dtype=torch.float32).masked_fill(~mask, -torch.inf),)


@pytest.fixture(scope="module")
def pools():
    split, _, excluded = families()
    keys = {s: set().union(*(group.keys() for group in kinds.values())) for s, kinds in split.items()}
    assert keys["train"].isdisjoint(keys["validation"])
    assert (keys["train"] | keys["validation"]).isdisjoint(excluded)
    return split


def test_revised_request_only_retries_the_rejected_policy_order():
    from types import SimpleNamespace
    from scripts.encore_branches import submit_continuation

    model = FirstLegal()
    model.layout = SimpleNamespace(encode_channel=lambda ch: np.zeros(1, dtype=np.float32))
    attempted = []
    def submit(side, order):
        attempted.append((side, order))
        if side == 1 and order == "move 1":
            raise ValueError("[Unavailable choice] Can't move: Hyper Voice is disabled")

    ch = SimpleNamespace(needs_action=True, mask=np.array([False, True]),
                         choice=lambda i: f"move {i + 1}")
    seat = SimpleNamespace(battle=SimpleNamespace(submit=submit), channel=lambda side: ch)
    counts = Counter()
    submit_continuation(model, seat, ["move 3", "move 1"], counts)
    assert attempted == [(0, "move 3"), (1, "move 1"), (1, "move 2")]
    assert counts["unavailable_retries"] == 1
    with pytest.raises(ValueError, match="Unavailable choice"):
        submit_continuation(model, seat, [None, "move 1"], counts, scripted_side=1)
    ch.mask[:] = [True, False]
    with pytest.raises(ValueError, match="Unavailable choice"):
        submit_continuation(model, seat, [None, "move 1"], counts)


def test_both_slots_and_sheets_hold_partner_and_target_constant(pools):
    rng = random.Random(712)
    model = FirstLegal()
    table = rl.action_table(FORMAT)
    for index in (0, 3, 5, 6, 16, 23):
        seat, meta = start(pools, index, rng)
        pair, = decisions(model, [seat])
        side, slot = meta["side"], meta["slot"]
        own, foe = pair[side], pair[1 - side]
        replies = eligible(pair, meta, table)
        assert set(replies) == set(MODES)
        foe_orders = [seat.command(1 - side, a).split(",") for a in replies.values()]
        assert len({o[1 - meta["foe_slot"]] for o in foe_orders}) == 1
        assert all(o[meta["foe_slot"]].strip().endswith(f" {slot + 1}") for o in foe_orders)
        mask = own.mask.copy()
        choices = alternatives(own, slot, table, "opening")
        assert set(choices) >= {"attack", "protect", "fakeout", "switch", "parent"}
        assert len({divmod(a, own.ch.view.space.slot_size)[1 - slot] for a in choices.values()}) == 1
        assert mask[list(choices.values())].all() and np.array_equal(mask, own.mask)
        assert all(foe.mask[a] for a in replies.values())


def test_terminal_forks_are_replayable_and_keep_aliases_paired(pools):
    rng = random.Random(71)
    table = rl.action_table(FORMAT)
    model = FirstLegal()
    item = start(pools, 0, rng)
    opening = next(roots(model, [item], table, rng, Counter()))

    def run():
        counts = Counter()
        row, = rollout(model, [opening], table, 2, random.Random(5), counts)
        meta, _, mask, _ = row
        assert counts["finished_games"] == 4 * len(set(meta["choices"].values()))
        assert counts["discarded_roots"] == 0
        assert item[0].battle.turn == 1
        assert meta["scores"]["attack"][meta["choices"]["attack"]] == meta["scores"]["encore"][meta["choices"]["attack"]]
        return json.dumps(meta), mask

    first, mask = run()
    assert run()[0] == first
    row = json.loads(first)
    actions, scores = targets([row], mask[None, :], 2)
    assert actions.shape == scores.shape == (1, len(set(row["choices"].values())))


def test_targets_validate_mask_pairing_split_and_kl():
    row = dict(choices={"parent": 1, "stay": 1, "switch": 2},
               phase="response", setup="fakeout", opponent="sableye",
               scores={"attack": {"1": [1, 0], "2": [1, 1]}, "encore": {"1": [0, 0], "2": [1, 0]}})
    summary = comparisons([row])["response/sableye/fakeout/switch_vs_stay"]
    assert summary["encore"] == dict(games_per_choice=2, option=1, baseline=0, better=1, worse=0)
    mask = np.array([[False, True, True]])
    a, q = targets([row], mask, 2)
    assert a.tolist() == [[1, 2]] and q.tolist() == [[0.25, 0.75]]
    with pytest.raises(ValueError, match="Illegal"):
        targets([row], ~mask, 2)
    with pytest.raises(ValueError, match="Invalid"):
        targets([row], mask, 3)
    with pytest.raises(ValueError, match="leakage"):
        splits([dict(split="train", own_family="a", foe_family="b"),
                dict(split="validation", own_family="b", foe_family="c")], [])
    p = torch.tensor([[-torch.inf, -1., -2.]]).log_softmax(1)
    assert kl(p, p, torch.as_tensor(mask)) == 0
