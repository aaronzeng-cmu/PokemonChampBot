"""Matchup-aware Singles preview head: shapes, invariances, gradients, and checkpoint round trip."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from config.regulation import REGULATION
from src.doubles.selfplay.native_slot_policy import EMPTY, ROW_EXTRAS
from src.singles.selfplay.native_singles_policy import ROSTER, NativeSinglesPolicyV1, SinglesSlotObservation

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def preview_batch():
    from src.doubles.selfplay.pikapro_env import load_pikapro

    pk = load_pikapro()
    from pikapro.rl import VecEnv, action_table

    dev = json.loads((ROOT / "config/selfplay/md_singles_dev_pool_v1.json").read_text(encoding="utf-8"))["teams"]
    fmt = REGULATION.singles_format
    pairs = [(dev[i]["packed_team"], dev[i + 5]["packed_team"]) for i in range(3)]
    env = VecEnv(fmt, n=3, teams=pairs, ots=False, threads=1, masks="joint", opponent="external", reward="terminal", hp="percent")
    st = env.reset(seed=11)
    layout = SinglesSlotObservation.from_columns(env.observation["columns"])
    enc = np.stack([layout.encode(st.obs[i, 0], env.view(i, 0)) for i in range(3)])
    return layout, action_table(fmt), pk.ActionSpace(fmt).slot_size, enc, st.masks[:, 0].copy()


def _model(layout, table, slot_size, head="matchup", seed=5):
    torch.manual_seed(seed)
    return NativeSinglesPolicyV1(layout, table, slot_size, width=32, preview_head=head).eval()


def _permute_foe_rows(enc: np.ndarray, layout: SinglesSlotObservation, perm: list[int]) -> np.ndarray:
    out = enc.copy()
    rows = out[:, : EMPTY * layout.row].reshape(len(out), EMPTY, layout.row)
    extras = out[:, layout.width + 2:].reshape(len(out), EMPTY, ROW_EXTRAS)
    foe = [ROSTER + j for j in perm]
    rows[:, ROSTER:2 * ROSTER] = rows[:, foe].copy()
    extras[:, ROSTER:2 * ROSTER] = extras[:, foe].copy()
    return out


def test_matchup_head_scores_previews_and_keeps_reserve_symmetry(preview_batch):
    layout, table, slot_size, enc, mask = preview_batch
    model = _model(layout, table, slot_size)
    with torch.inference_mode():
        lp, value = model(torch.as_tensor(enc), torch.as_tensor(mask))
    assert lp.shape == (3, slot_size + 120) and value.shape == (3,)
    assert torch.isfinite(lp[torch.as_tensor(mask)]).all()
    orders = np.asarray(table["preview_orders"])
    i_012 = slot_size + int(np.where((orders == [0, 1, 2]).all(axis=1))[0][0])
    i_021 = slot_size + int(np.where((orders == [0, 2, 1]).all(axis=1))[0][0])
    assert torch.allclose(lp[:, i_012], lp[:, i_021], atol=1e-6)


def test_matchup_head_ignores_the_order_of_the_opponents_rows(preview_batch):
    layout, table, slot_size, enc, mask = preview_batch
    model = _model(layout, table, slot_size)
    shuffled = _permute_foe_rows(enc, layout, [3, 0, 5, 1, 4, 2])
    assert not np.array_equal(shuffled, enc)
    with torch.inference_mode():
        a, _ = model(torch.as_tensor(enc), torch.as_tensor(mask))
        b, _ = model(torch.as_tensor(shuffled), torch.as_tensor(mask))
    legal = torch.as_tensor(mask)
    assert torch.allclose(a[legal], b[legal], atol=1e-5)


def test_matchup_head_depends_on_each_opponent_not_only_their_average(preview_batch):
    """Swapping one opponent changes own-slot preferences relative to each other (not just a shared shift)."""
    layout, table, slot_size, enc, mask = preview_batch
    model = _model(layout, table, slot_size)
    other = enc.copy()
    rows = other[:, : EMPTY * layout.row].reshape(3, EMPTY, layout.row)
    extras = other[:, layout.width + 2:].reshape(3, EMPTY, ROW_EXTRAS)
    rows[0, ROSTER] = rows[1, ROSTER]  # lane 0 meets lane 1's first opponent instead of its own
    extras[0, ROSTER] = extras[1, ROSTER]
    with torch.inference_mode():
        a, _ = model(torch.as_tensor(enc[:1]), torch.as_tensor(mask[:1]))
        b, _ = model(torch.as_tensor(other[:1]), torch.as_tensor(mask[:1]))
    da = a[0, slot_size:] - a[0, slot_size:].mean()
    db = b[0, slot_size:] - b[0, slot_size:].mean()
    assert not torch.allclose(da, db, atol=1e-4)


def test_matchup_head_trains_and_leaves_battle_rows_alone(preview_batch):
    layout, table, slot_size, enc, mask = preview_batch
    model = _model(layout, table, slot_size).train()
    battle_mask = np.zeros_like(mask[:1])
    battle_mask[0, 0] = True  # a row with no legal preview action skips the matchup path
    lp, _ = model(torch.as_tensor(np.concatenate([enc, enc[:1]])), torch.as_tensor(np.concatenate([mask, battle_mask])))
    assert float(lp[3, 0].detach()) == 0.0  # the only legal action gets log-prob 0
    lp[:3, slot_size:].clamp(min=-50).sum().backward()
    assert model.matchup_pair[0].weight.grad is not None and model.matchup_pair[0].weight.grad.abs().sum() > 0


def test_checkpoint_round_trip_rebuilds_the_matchup_head(preview_batch, tmp_path):
    from src.singles.selfplay.native_singles_showdown import load_native_singles_checkpoint

    layout, table, slot_size, enc, mask = preview_batch
    model = _model(layout, table, slot_size)
    path = tmp_path / "final.pt"
    torch.save({"model": model.state_dict(), "cursor": {"rounds": 1},
                "config": {"format_id": REGULATION.singles_format, "width": 32, "preview_head": "matchup"}}, path)
    loaded, _, _, info = load_native_singles_checkpoint(path, REGULATION.singles_format)
    assert info["preview_head"] == "matchup"
    with torch.inference_mode():
        a, _ = model(torch.as_tensor(enc), torch.as_tensor(mask))
        b, _ = loaded(torch.as_tensor(enc), torch.as_tensor(mask))
    assert torch.equal(a, b)


def test_unknown_preview_head_is_rejected(preview_batch):
    layout, table, slot_size, _, _ = preview_batch
    with pytest.raises(ValueError):
        NativeSinglesPolicyV1(layout, table, slot_size, width=32, preview_head="attention")


def test_evaluator_enforces_pinned_checkpoint_hash_and_preview_head(tmp_path):
    import hashlib

    from scripts.eval_singles_native_pilot import _check_candidate

    ckpt = tmp_path / "final.pt"
    ckpt.write_bytes(b"weights")
    sha = hashlib.sha256(b"weights").hexdigest()
    info = {"preview_mode": "learned", "preview_head": "additive"}
    _check_candidate("c", {"preview_mode": "learned", "checkpoint_sha256": sha, "preview_head": "additive"}, ckpt, info)
    _check_candidate("c", {"preview_mode": "learned", "preview_head": "chosen at launch from a verdict"}, ckpt, info)
    with pytest.raises(ValueError, match="checkpoint_sha256"):
        _check_candidate("c", {"preview_mode": "learned", "checkpoint_sha256": "0" * 64}, ckpt, info)
    with pytest.raises(ValueError, match="preview head"):
        _check_candidate("c", {"preview_mode": "learned", "preview_head": "matchup"}, ckpt, info)
    with pytest.raises(ValueError, match="preview mode"):
        _check_candidate("c", {"preview_mode": "fixed_top3"}, ckpt, info)


def test_pooled_decision_pools_matchups_and_takes_the_first_satisfied_verdict():
    from scripts.eval_singles_native_pilot import _pooled_decision

    fams = [f"f{i}" for i in range(10)]

    def rows(pattern: list[float], reps: int) -> list[dict]:
        vals = pattern * reps
        return [{"score_a": v, "outcome_a": "win" if v == 1 else "loss", "technical_failure": False, "pair_idx": i // 2,
                 "a_family": fams[i % 10], "b_family": fams[(i + 1) % 10], "pair_cohort": "x", "game_index": i}
                for i, v in enumerate(vals)]

    protocol = {
        "primary_candidate": "m",
        "pooled_gates": {"A1": {"matchups": ["m_vs_a", "m_vs_a__human_md"], "lb": 0.50},
                         "A2": {"matchups": ["m_vs_a"], "lb": 0.45}},
        "verdict_order": [{"verdict": "ADOPT", "requires": ["G1_head_to_head", "A1", "A2"]},
                          {"verdict": "NON_INFERIOR", "requires": ["G1_head_to_head", "A2"]},
                          {"verdict": "REJECT", "requires": []}],
    }
    gates = {"m": {"G1_head_to_head": {"pass": True}}}
    strong, even = [1.0] * 40 + [0.0] * 10, [1.0] * 10 + [0.0] * 10
    results = {"m_vs_a": {"rows": rows(strong, 6)}, "m_vs_a__human_md": {"rows": rows(strong, 4)}}
    d = _pooled_decision(protocol, results, {}, gates)
    assert d["verdict"] == "ADOPT" and d["pooled_gates"]["A1"]["games"] == 500
    results = {"m_vs_a": {"rows": rows(even, 15)}, "m_vs_a__human_md": {"rows": rows(even, 10)}}
    assert _pooled_decision(protocol, results, {}, gates)["verdict"] == "NON_INFERIOR"
    gates = {"m": {"G1_head_to_head": {"pass": False}}}
    assert _pooled_decision(protocol, results, {}, gates)["verdict"] == "REJECT"
