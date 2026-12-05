"""Verify physical-slot swap equivariance and value invariance for NativeSlotPolicyV2."""
from __future__ import annotations

import numpy as np
import torch

from src.doubles.selfplay.native_slot_policy import ACTIVE, SlotObservation
from src.doubles.selfplay.native_slot_policy_v2 import NativeSlotPolicyV2
from src.doubles.selfplay.pikapro_env import FORMAT, load_pikapro


def test_native_slot_policy_v2_swap_equivariance():
    pk = load_pikapro()
    from pikapro.rl import VecEnv, action_table

    # Minimal valid packed team from Pikapro's built-in smoke format or corpus.
    import json
    from pathlib import Path

    corpus = json.loads((Path(__file__).resolve().parents[2] / 'tmp/selfplay-p1b-build-05/corpus-train.json').read_text(encoding='utf-8'))
    teams = ((corpus['teams'][0]['packed_team'], corpus['teams'][1]['packed_team']),)
    env = VecEnv(FORMAT, n=1, teams=teams, threads=1, masks='joint', opponent='external')
    layout = SlotObservation.from_columns(env.observation['columns'])
    slot_size = pk.ActionSpace(FORMAT).slot_size
    model = NativeSlotPolicyV2(layout, action_table(FORMAT), slot_size, width=64).eval()

    # Construct synthetic active battle observation with two distinct own active slots (0 and 1).
    rng = np.random.default_rng(42)
    obs = rng.normal(size=(4, layout.size)).astype(np.float32) * 0.2
    obs[:, layout.width:layout.width + 2 * ACTIVE] = np.array([
        [0, 1, 6, 7],
        [2, 5, 8, 9],
        [3, 1, 10, 6],
        [4, 0, 11, 7],
    ], dtype=np.float32)

    mask = np.zeros((4, env.mask_width), dtype=bool)
    joint = np.zeros((4, slot_size, slot_size), dtype=bool)
    # Legal actions for slot 0 and slot 1 (non-symmetric mask to verify transposition).
    joint[:, :5, 2:9] = True
    mask[:, :slot_size * slot_size] = joint.reshape(4, -1)

    # Swapped physical active slots (own0 <-> own1), plus transposed joint mask.
    obs_swap = obs.copy()
    obs_swap[:, layout.width:layout.width + 2] = obs[:, [layout.width + 1, layout.width]]
    # Note: self_target / slot-relative targets in mask also swap between slots 0 and 1;
    # for actions whose target is NOT own active 0/1 (indices 0..slot_size), check pure non-ally moves/switches.
    table = action_table(FORMAT)
    targets = np.array(table['target'][:slot_size])
    non_ally = (targets != 3) & (targets != 4)  # exclude ally/self-slot targets whose slot index flips
    joint_clean = joint & non_ally[None, :, None] & non_ally[None, None, :]
    mask[:, :slot_size * slot_size] = joint_clean.reshape(4, -1)
    mask_swap = np.zeros_like(mask)
    mask_swap[:, :slot_size * slot_size] = joint_clean.transpose(0, 2, 1).reshape(4, -1)

    with torch.no_grad():
        lp1, v1 = model(torch.as_tensor(obs), torch.as_tensor(mask))
        lp2, v2 = model(torch.as_tensor(obs_swap), torch.as_tensor(mask_swap))

    j1 = lp1[:, :slot_size * slot_size].reshape(4, slot_size, slot_size)
    j2 = lp2[:, :slot_size * slot_size].reshape(4, slot_size, slot_size).transpose(1, 2)
    legal = torch.as_tensor(joint_clean)
    max_log_err = float((j1[legal] - j2[legal]).abs().max())
    max_val_err = float((v1 - v2).abs().max())
    assert max_log_err < 1e-5, f'Log-prob swap error too large: {max_log_err}'
    assert max_val_err < 1e-5, f'Value swap error too large: {max_val_err}'
