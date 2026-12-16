"""Score Pikapro choices from the Pokémon and move that each choice addresses."""

from dataclasses import dataclass, replace

import numpy as np
import torch
from torch import nn

from .common import require
from .public_status import STATUS_WIDTH


ROSTER = 6
ACTIVE = 2
MOVES = 4
STATS = ('atk', 'def', 'spa', 'spd', 'spe')
EMPTY = 2*ROSTER
MON_EXTRAS = 1 + len(STATS)
MOVE_EXTRAS = 2
ROW_EXTRAS = MON_EXTRAS + MOVES*MOVE_EXTRAS


@dataclass(frozen=True)
class SlotObservation:
    width: int
    row: int
    move_at: int
    move_step: int
    status_version: int = 0

    def configured(self, config):
        version = config.get("status_version", 0)
        require(version in (0, 1), f"Unsupported status observation version {version}")
        return replace(self, status_version=version)

    @classmethod
    def from_columns(cls, columns):
        row = columns.index('own1.present')
        move = columns.index('own0.move0_known')
        move_step = columns.index('own0.move1_known') - move
        require(move + MOVES*move_step == row and columns[0] == 'own0.present',
                'Unexpected Pikapro roster layout')
        prefixes = [f'{side}{i}.' for side in ('own', 'foe') for i in range(ROSTER)]
        expected_fields = [name.removeprefix('own0.') for name in columns[:row]]
        require([prefix + name for prefix in prefixes for name in expected_fields] == list(columns[:EMPTY*row]),
                'Pikapro roster rows differ by player or position')
        return cls(len(columns), row, move, move_step)

    @property
    def base_size(self):
        return self.width + 2*ACTIVE + EMPTY*ROW_EXTRAS

    @property
    def size(self):
        return self.base_size + (EMPTY * STATUS_WIDTH if self.status_version else 0)

    def encode_channel(self, channel):
        if not self.status_version:
            return self.encode(channel.obs, channel.view)
        view = channel.view
        status = channel.public_status.encode(view, channel.side, channel.status_menu, channel.mask)
        return self.encode(channel.obs, view, status)

    def encode(self, obs, view, status=None):
        """Add public physical slot addresses, stats and known move properties."""
        result = np.zeros(self.size, dtype=np.float32)
        result[:self.width] = obs
        slots = result[self.width:self.width+2*ACTIVE]
        slots.fill(EMPTY)
        for i, pokemon in enumerate(view.all_active_pokemons):
            if pokemon is not None:
                slots[i] = pokemon.row + (ROSTER if i >= ACTIVE else 0)
        if self.status_version:
            require(status is not None, "Status observations require public move history")
            result[self.base_size:] = status
        extras = result[self.width+2*ACTIVE:self.base_size].reshape(EMPTY, ROW_EXTRAS)
        for side, team in enumerate((view.team, view.opponent_team)):
            for pokemon in team.values():
                cells = extras[side*ROSTER+pokemon.row]
                stats = pokemon.stats if side == 0 else pokemon.base_stats
                hp = pokemon.max_hp if side == 0 else stats.get('hp', 0)
                cells[:MON_EXTRAS] = [hp, *(stats.get(name) or 0 for name in STATS)]
                cells[:MON_EXTRAS] /= 255.
                for move in pokemon.moves.values():
                    if 0 <= move.slot < MOVES:
                        i = MON_EXTRAS + MOVE_EXTRAS*move.slot
                        cells[i:i+MOVE_EXTRAS] = float(move.accuracy), move.priority/8.
        return result


def _gather_rows(values, indices):
    """Index the row axis with an arbitrary trailing list of indices per battle."""
    battles = torch.arange(values.shape[0], device=values.device)
    battles = battles.reshape((-1,) + (1,)*(indices.ndim-1))
    return values[battles, indices]


def _masked_logs(scores, legal):
    # Some conditional rows have no legal completion. Keep their internal
    # normalizer finite, then exclude all of their entries from the output.
    finite = torch.where(legal.any(dim=-1, keepdim=True), scores.masked_fill(~legal, -torch.inf), 0.)
    return finite.log_softmax(dim=-1).masked_fill(~legal, -torch.inf)


class NativeSlotPolicy(nn.Module):
    """A shared action encoder and a conditional distribution over the second actor."""

    def __init__(self, layout, table, slot_size, *, width=64):
        super().__init__()
        self.layout, self.slot_size = layout, slot_size
        self.joint_size = slot_size*slot_size
        self.move_encoder = nn.Sequential(nn.Linear(layout.move_step+MOVE_EXTRAS, width), nn.GELU())
        self.member_encoder = nn.Sequential(nn.Linear(layout.move_at+MON_EXTRAS+width, width), nn.GELU())
        self.board = nn.Sequential(nn.Linear(layout.width-EMPTY*layout.row+2*width, width), nn.LayerNorm(width), nn.GELU())
        # Kind, Mega, and the target's relation to the actor. Position itself
        # enters only by retrieving the Pokémon that occupies it.
        self.action_encoder = nn.Sequential(nn.Linear(4*width+6, width), nn.LayerNorm(width), nn.GELU(),
                                            nn.Linear(width, width), nn.GELU())
        self.action_score = nn.Linear(width, 1)
        self.condition_first = nn.Linear(width, 16, bias=False)
        self.condition_second = nn.Linear(width, 16, bias=False)
        self.preview_score = nn.Sequential(nn.Linear(2*width, width), nn.GELU(), nn.Linear(width, 4))
        self.value = nn.Linear(width, 1)
        kind, targets, moves, switches, gimmick = (
            np.array(table[key][:slot_size], dtype=np.int64) for key in ('kind', 'target', 'move_slot', 'switch', 'gimmick'))
        preview = np.array(table['preview_orders'], dtype=np.int64)
        require(set(kind) == {0, 1, 2} and 0 <= targets.max() <= 2*ACTIVE and preview.shape[1] == 4,
                'Expected doubles move, switch, pass and ordered bring-four actions')
        lookup = np.array([2*ACTIVE, ACTIVE, ACTIVE+1, 0, 1])
        targets = lookup[np.maximum(targets, 0)]
        switches = np.where(kind == 1, switches, EMPTY)
        flags = np.stack((kind == 0, kind == 1, kind == 2, gimmick > 0, (targets >= ACTIVE) & (targets < 2*ACTIVE)), 1)
        for name, array in (('move_slot', np.maximum(moves, 0)), ('switch_row', switches), ('target_slot', targets),
                            ('is_move', kind == 0), ('relative_flags', flags.astype(np.float32)),
                            ('preview_order', preview)):
            self.register_buffer(name, torch.as_tensor(array), persistent=False)

    def forward(self, obs, mask):
        layout = self.layout
        fields = obs[:, EMPTY*layout.row:layout.width]
        rows = obs[:, :EMPTY*layout.row].reshape(-1, EMPTY, layout.row)
        active = obs[:, layout.width:layout.width+2*ACTIVE].to(dtype=torch.long)
        extras = obs[:, layout.width+2*ACTIVE:].reshape(-1, EMPTY, ROW_EXTRAS)
        move_rows = rows[:, :, layout.move_at:].reshape(-1, EMPTY, MOVES, layout.move_step)
        move_extras = extras[:, :, MON_EXTRAS:].reshape(-1, EMPTY, MOVES, MOVE_EXTRAS)
        moves = self.move_encoder(torch.cat((move_rows, move_extras), dim=-1))
        moves = moves*move_rows[:, :, :, :1]
        members = self.member_encoder(torch.cat((rows[:, :, :layout.move_at], extras[:, :, :MON_EXTRAS],
                                                  moves.mean(dim=2)), dim=-1))
        members = members*rows[:, :, :1]
        board = self.board(torch.cat((members[:, :ROSTER].mean(dim=1), members[:, ROSTER:].mean(dim=1), fields), dim=1))
        members = torch.cat((members, torch.zeros_like(members[:, :1])), 1)
        moves = torch.cat((moves, torch.zeros_like(moves[:, :1])), 1)

        actor = _gather_rows(members, active[:, :ACTIVE])
        actor_moves = _gather_rows(moves, active[:, :ACTIVE])[:, :, self.move_slot]
        actor_moves = actor_moves*self.is_move.reshape(1, 1, -1, 1)
        destinations = torch.cat((active, torch.full_like(active[:, :1], EMPTY)), 1)[:, self.target_slot]
        destinations = torch.where(self.switch_row == EMPTY, destinations, self.switch_row)
        target = _gather_rows(members, destinations)[:, None].expand(-1, ACTIVE, -1, -1)
        self_target = (self.target_slot[None, :] == torch.arange(ACTIVE, device=obs.device)[:, None])
        flags = torch.cat((self.relative_flags.expand(ACTIVE, -1, -1), self_target[..., None].to(obs.dtype)), dim=-1)
        flags = flags[None].expand(len(obs), -1, -1, -1)
        features = self.action_encoder(torch.cat((actor[:, :, None].expand(-1, -1, self.slot_size, -1), actor_moves,
                                                  target, board[:, None, None].expand(-1, ACTIVE, self.slot_size, -1),
                                                  flags), dim=-1))

        # Resolve the conditional order by stable roster identity so swapping
        # the physical slots only relabels the joint action distribution.
        reverse = active[:, 1] < active[:, 0]
        first = torch.where(reverse[:, None, None], features[:, 1], features[:, 0])
        second = torch.where(reverse[:, None, None], features[:, 0], features[:, 1])
        legal = mask[:, :self.joint_size].reshape(-1, self.slot_size, self.slot_size)
        legal = torch.where(reverse[:, None, None], legal.transpose(1, 2), legal)
        score0 = self.action_score(first).squeeze(-1)
        score1 = self.action_score(second).transpose(1, 2) + (
            self.condition_first(first) @ self.condition_second(second).transpose(1, 2))*0.25
        joint = _masked_logs(score0, legal.any(dim=2))[:, :, None] + _masked_logs(score1, legal)
        joint = torch.where(reverse[:, None, None], joint.transpose(1, 2), joint)

        ranked = self.preview_score(torch.cat((members[:, :ROSTER], board[:, None].expand(-1, ROSTER, -1)), dim=-1))
        preview = ranked[:, self.preview_order, torch.arange(4, device=obs.device)].sum(dim=2)
        preview = _masked_logs(preview, mask[:, self.joint_size:])
        logs = torch.cat((joint.flatten(1), preview), dim=1)
        return logs, self.value(board).flatten().tanh()
