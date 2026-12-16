"""Slot-equivariant native Pikapro policy v2 with active-pair board summary and partner context."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .native_slot_policy import (
    ACTIVE,
    EMPTY,
    MON_EXTRAS,
    MOVE_EXTRAS,
    MOVES,
    ROSTER,
    ROW_EXTRAS,
    SlotObservation,
    _gather_rows,
    _masked_logs,
)
from .common import require
from .public_status import MEMBER_FIELDS, MOVE_FIELDS, STATUS_WIDTH


class NativeSlotPolicyV2(nn.Module):
    """Slot-equivariant doubles policy with explicit active-pair board summary, partner context, and MLP critic."""

    def __init__(self, layout: SlotObservation, table: dict, slot_size: int, *, width: int = 128, cond_dim: int = 32):
        super().__init__()
        self.layout, self.slot_size = layout, slot_size
        self.joint_size = slot_size * slot_size
        self.width = width
        self.cond_dim = cond_dim

        self.move_encoder = nn.Sequential(
            nn.Linear(layout.move_step + MOVE_EXTRAS, width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.GELU(),
        )
        # Member encoder sees both mean and max over known moves so key moves (Protect, Fake Out, high-BP STAB) stand out.
        self.member_encoder = nn.Sequential(
            nn.Linear(layout.move_at + MON_EXTRAS + 2 * width, width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.GELU(),
        )
        # Symmetric active-pair + roster summaries (invariant to swapping active 0 and active 1).
        board_in = (layout.width - EMPTY * layout.row) + 6 * width
        self.board = nn.Sequential(
            nn.Linear(board_in, width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.GELU(),
        )
        # Action encoder sees actor, partner, actor_move, target, board, and relative flags.
        self.action_encoder = nn.Sequential(
            nn.Linear(5 * width + 6, width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.GELU(),
        )
        self.action_score = nn.Linear(width, 1)
        self.condition_first = nn.Linear(width, cond_dim, bias=False)
        self.condition_second = nn.Linear(width, cond_dim, bias=False)
        self.preview_score = nn.Sequential(
            nn.Linear(2 * width, width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Linear(width, 4),
        )
        self.value = nn.Sequential(
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Linear(width, 1),
        )

        if layout.status_version:
            self.status_member = nn.Linear(len(MEMBER_FIELDS), width, bias=False)
            self.status_move = nn.Linear(len(MOVE_FIELDS), width, bias=False)
            nn.init.zeros_(self.status_member.weight)
            nn.init.zeros_(self.status_move.weight)

        kind, targets, moves, switches, gimmick = (
            np.array(table[key][:slot_size], dtype=np.int64)
            for key in ('kind', 'target', 'move_slot', 'switch', 'gimmick')
        )
        preview = np.array(table['preview_orders'], dtype=np.int64)
        require(set(kind) == {0, 1, 2} and 0 <= targets.max() <= 2 * ACTIVE and preview.shape[1] == 4,
                'Expected doubles move, switch, pass and ordered bring-four actions')
        lookup = np.array([2 * ACTIVE, ACTIVE, ACTIVE + 1, 0, 1])
        targets = lookup[np.maximum(targets, 0)]
        switches = np.where(kind == 1, switches, EMPTY)
        flags = np.stack((kind == 0, kind == 1, kind == 2, gimmick > 0, (targets >= ACTIVE) & (targets < 2 * ACTIVE)), 1)
        for name, array in (
            ('move_slot', np.maximum(moves, 0)),
            ('switch_row', switches),
            ('target_slot', targets),
            ('is_move', kind == 0),
            ('relative_flags', flags.astype(np.float32)),
            ('preview_order', preview),
        ):
            self.register_buffer(name, torch.as_tensor(array), persistent=False)

    def initialize_from(self, weights):
        """Allow only the two zero projections to be absent from a legacy parent."""
        if self.layout.status_version and "status_member.weight" not in weights and "status_move.weight" not in weights:
            weights = {**weights, "status_member.weight": torch.zeros_like(self.status_member.weight),
                       "status_move.weight": torch.zeros_like(self.status_move.weight)}
        self.load_state_dict(weights, strict=True)

    def forward(self, obs: torch.Tensor, mask: torch.Tensor):
        layout = self.layout
        fields = obs[:, EMPTY * layout.row:layout.width]
        rows = obs[:, :EMPTY * layout.row].reshape(-1, EMPTY, layout.row)
        active = obs[:, layout.width:layout.width + 2 * ACTIVE].to(dtype=torch.long)
        extras = obs[:, layout.width + 2 * ACTIVE:layout.base_size].reshape(-1, EMPTY, ROW_EXTRAS)

        move_rows = rows[:, :, layout.move_at:].reshape(-1, EMPTY, MOVES, layout.move_step)
        move_extras = extras[:, :, MON_EXTRAS:].reshape(-1, EMPTY, MOVES, MOVE_EXTRAS)
        move_known = move_rows[:, :, :, :1]
        moves = self.move_encoder(torch.cat((move_rows, move_extras), dim=-1))
        if layout.status_version:
            status = obs[:, layout.base_size:].reshape(-1, EMPTY, STATUS_WIDTH)
            move_status = status[:, :, len(MEMBER_FIELDS):].reshape(-1, EMPTY, MOVES, len(MOVE_FIELDS))
            moves = moves + self.status_move(move_status)
        moves = moves * move_known
        moves_mean = moves.mean(dim=2)
        moves_max = moves.masked_fill(move_known <= 0, -1e4).max(dim=2).values
        has_any_move = (move_known.sum(dim=2) > 0).to(obs.dtype)
        moves_max = moves_max * has_any_move

        present = rows[:, :, :1]
        members = self.member_encoder(torch.cat((
            rows[:, :, :layout.move_at],
            extras[:, :, :MON_EXTRAS],
            moves_mean,
            moves_max,
        ), dim=-1))
        if layout.status_version:
            members = members + self.status_member(status[:, :, :len(MEMBER_FIELDS)])
        members = members * present

        members_pad = torch.cat((members, torch.zeros_like(members[:, :1])), dim=1)
        moves_pad = torch.cat((moves, torch.zeros_like(moves[:, :1])), dim=1)

        # Symmetric active-pair summaries (invariant to swapping active 0 and active 1).
        own_active = _gather_rows(members_pad, active[:, :ACTIVE])
        foe_active = _gather_rows(members_pad, active[:, ACTIVE:])
        board = self.board(torch.cat((
            members[:, :ROSTER].mean(dim=1),
            members[:, ROSTER:].mean(dim=1),
            own_active.mean(dim=1),
            own_active.max(dim=1).values,
            foe_active.mean(dim=1),
            foe_active.max(dim=1).values,
            fields,
        ), dim=1))

        actor = own_active
        partner = _gather_rows(members_pad, active[:, [1, 0]])
        actor_moves = _gather_rows(moves_pad, active[:, :ACTIVE])[:, :, self.move_slot]
        actor_moves = actor_moves * self.is_move.reshape(1, 1, -1, 1)
        destinations = torch.cat((active, torch.full_like(active[:, :1], EMPTY)), dim=1)[:, self.target_slot]
        destinations = torch.where(self.switch_row == EMPTY, destinations, self.switch_row)
        target = _gather_rows(members_pad, destinations)[:, None].expand(-1, ACTIVE, -1, -1)
        self_target = (self.target_slot[None, :] == torch.arange(ACTIVE, device=obs.device)[:, None])
        flags = torch.cat((self.relative_flags.expand(ACTIVE, -1, -1), self_target[..., None].to(obs.dtype)), dim=-1)
        flags = flags[None].expand(len(obs), -1, -1, -1)

        features = self.action_encoder(torch.cat((
            actor[:, :, None].expand(-1, -1, self.slot_size, -1),
            partner[:, :, None].expand(-1, -1, self.slot_size, -1),
            actor_moves,
            target,
            board[:, None, None].expand(-1, ACTIVE, self.slot_size, -1),
            flags,
        ), dim=-1))

        # Resolve conditional order by stable roster identity for exact physical-slot equivariance.
        reverse = active[:, 1] < active[:, 0]
        first = torch.where(reverse[:, None, None], features[:, 1], features[:, 0])
        second = torch.where(reverse[:, None, None], features[:, 0], features[:, 1])
        legal = mask[:, :self.joint_size].reshape(-1, self.slot_size, self.slot_size)
        legal = torch.where(reverse[:, None, None], legal.transpose(1, 2), legal)
        score0 = self.action_score(first).squeeze(-1)
        scale = float(self.cond_dim) ** -0.5
        score1 = self.action_score(second).transpose(1, 2) + (
            self.condition_first(first) @ self.condition_second(second).transpose(1, 2)
        ) * scale
        joint = _masked_logs(score0, legal.any(dim=2))[:, :, None] + _masked_logs(score1, legal)
        joint = torch.where(reverse[:, None, None], joint.transpose(1, 2), joint)

        ranked = self.preview_score(torch.cat((members[:, :ROSTER], board[:, None].expand(-1, ROSTER, -1)), dim=-1))
        preview = ranked[:, self.preview_order, torch.arange(4, device=obs.device)].sum(dim=2)
        preview = _masked_logs(preview, mask[:, self.joint_size:])
        logs = torch.cat((joint.flatten(1), preview), dim=1)
        return logs, self.value(board).flatten().tanh()
