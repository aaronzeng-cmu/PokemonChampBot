"""One-active slot-equivariant native Pikapro policy and semantic codec for Champions BSS Singles.

Designed specifically for ``REGULATION.singles_format`` (``gen9championsbssregmd`` / ``championsbss``):
  - ``SinglesSlotObservation`` fixes the one-active indexing (``view.all_active_pokemons[0]`` is own
    active row ``0..5``; ``view.all_active_pokemons[1]`` is opponent active row ``6..11``).
  - ``NativeSinglesPolicyV1`` scores the 15 one-active battle actions (4 moves x normal/Mega,
    6 roster switches, 1 pass/struggle) and all 120 ordered bring-3 preview selections with a
    reserve-order-symmetric ``(lead_score, reserve_score)`` preview head and terminal-reward critic.
    ``preview_head="additive"`` (default, the original) scores each own member from (member, board);
    ``preview_head="matchup"`` also feeds each own member's mean and max pairwise matchup embedding
    against the opponent's six, so leads and reserves can depend on which opponents they face.
  - ``semantic_legal_actions_from_pikapro`` and ``semantic_legal_actions_from_showdown`` map
    legal decisions strictly by semantic meaning (move id + Mega flag, switch species id,
    bring-3 lead + reserve set) rather than raw library action indices.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import nn

from src.doubles.selfplay.common import require
from src.doubles.selfplay.native_slot_policy import (
    EMPTY,
    MON_EXTRAS,
    MOVE_EXTRAS,
    MOVES,
    ROSTER,
    ROW_EXTRAS,
    STATS,
    _gather_rows,
    _masked_logs,
)

SINGLES_ACTIVE = 1
PREVIEW_HEADS = ("additive", "matchup")


def _norm_id(value: object) -> str:
    return "".join(ch for ch in str(value or "").lower() if ch.isalnum())


@dataclass(frozen=True)
class SinglesSlotObservation:
    """Observation adapter for Pikapro ``championsbss`` (1 active per side, 6-mon rosters)."""

    width: int
    row: int
    move_at: int
    move_step: int

    @classmethod
    def from_columns(cls, columns: list[str] | tuple[str, ...]) -> "SinglesSlotObservation":
        cols = list(columns)
        row = cols.index("own1.present")
        move = cols.index("own0.move0_known")
        move_step = cols.index("own0.move1_known") - move
        require(
            move + MOVES * move_step == row and cols[0] == "own0.present",
            "Unexpected Pikapro Singles roster column layout",
        )
        prefixes = [f"{side}{i}." for side in ("own", "foe") for i in range(ROSTER)]
        expected_fields = [name.removeprefix("own0.") for name in cols[:row]]
        require(
            [prefix + name for prefix in prefixes for name in expected_fields] == cols[: EMPTY * row],
            "Pikapro Singles roster rows differ by player or position",
        )
        return cls(len(cols), row, move, move_step)

    @property
    def size(self) -> int:
        return self.width + 2 * SINGLES_ACTIVE + EMPTY * ROW_EXTRAS

    def encode(self, obs: np.ndarray, view: Any) -> np.ndarray:
        """Append own/foe active roster row indices (1 per side), own stats, foe base stats, and move metadata."""
        result = np.zeros(self.size, dtype=np.float32)
        result[: self.width] = obs
        slots = result[self.width : self.width + 2 * SINGLES_ACTIVE]
        slots.fill(EMPTY)

        own_act = getattr(view, "active_pokemon", None)
        foe_act = getattr(view, "opponent_active_pokemon", None)
        if own_act is None and foe_act is None:
            all_act = getattr(view, "all_active_pokemons", ())
            if len(all_act) >= 1 and all_act[0] is not None:
                own_act = all_act[0]
            if len(all_act) >= 2 and all_act[1] is not None:
                foe_act = all_act[1]

        if own_act is not None:
            slots[0] = float(own_act.row)
        if foe_act is not None:
            slots[1] = float(ROSTER + foe_act.row)

        extras = result[self.width + 2 * SINGLES_ACTIVE :].reshape(EMPTY, ROW_EXTRAS)
        for side, team in enumerate((view.team, view.opponent_team)):
            for pokemon in team.values():
                cells = extras[side * ROSTER + pokemon.row]
                stats = pokemon.stats if side == 0 else pokemon.base_stats
                hp = pokemon.max_hp if side == 0 else stats.get("hp", 0)
                cells[:MON_EXTRAS] = [hp, *(stats.get(name) or 0 for name in STATS)]
                cells[:MON_EXTRAS] /= 255.0
                for move in pokemon.moves.values():
                    if 0 <= move.slot < MOVES:
                        idx = MON_EXTRAS + MOVE_EXTRAS * move.slot
                        cells[idx : idx + MOVE_EXTRAS] = float(move.accuracy), float(move.priority) / 8.0
        return result


class NativeSinglesPolicyV1(nn.Module):
    """Slot-equivariant one-active policy + bring-3 preview head + critic for Champions BSS Singles."""

    def __init__(
        self,
        layout: SinglesSlotObservation,
        table: dict[str, Any],
        slot_size: int,
        *,
        width: int = 128,
        preview_head: str = "additive",
    ):
        super().__init__()
        require(preview_head in PREVIEW_HEADS, f"Unknown preview_head {preview_head!r}")
        self.layout = layout
        self.slot_size = int(slot_size)
        self.width = int(width)
        self.preview_head = preview_head

        self.move_encoder = nn.Sequential(
            nn.Linear(layout.move_step + MOVE_EXTRAS, width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.GELU(),
        )
        self.member_encoder = nn.Sequential(
            nn.Linear(layout.move_at + MON_EXTRAS + 2 * width, width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.GELU(),
        )
        board_in = (layout.width - EMPTY * layout.row) + 4 * width
        self.board = nn.Sequential(
            nn.Linear(board_in, width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.GELU(),
        )
        # Action encoder sees (actor, foe_active, actor_move, switch_or_foe_target, board, flags[4])
        self.action_encoder = nn.Sequential(
            nn.Linear(5 * width + 4, width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Linear(width, width),
            nn.GELU(),
        )
        self.action_score = nn.Linear(width, 1)
        # Reserve-order-symmetric bring-3 head: outputs [lead_score, reserve_score] per roster slot.
        # Input: (member, board), plus mean/max pairwise matchup vs the opponent's six for the matchup head.
        self.preview_score = nn.Sequential(
            nn.Linear((2 if preview_head == "additive" else 4) * width, width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Linear(width, 2),
        )
        self.value = nn.Sequential(
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Linear(width, 1),
        )
        if preview_head == "matchup":
            # Created last so the additive head's parameter initialization is unchanged.
            self.matchup_pair = nn.Sequential(
                nn.Linear(2 * width, width),
                nn.LayerNorm(width),
                nn.GELU(),
                nn.Linear(width, width),
                nn.GELU(),
            )

        kind = np.array(table["kind"][: self.slot_size], dtype=np.int64)
        moves = np.array(table["move_slot"][: self.slot_size], dtype=np.int64)
        switches = np.array(table["switch"][: self.slot_size], dtype=np.int64)
        gimmick = np.array(table["gimmick"][: self.slot_size], dtype=np.int64)
        preview = np.array(table["preview_orders"], dtype=np.int64)
        require(
            set(kind).issubset({0, 1, 2}) and {0, 1}.issubset(set(kind)) and preview.ndim == 2 and preview.shape[1] == 3,
            f"Expected Singles move/switch/pass + bring-3 preview table, got kinds={set(kind)} preview={preview.shape}",
        )
        switch_rows = np.where(kind == 1, switches, EMPTY)
        flags = np.stack((kind == 0, kind == 1, kind == 2, gimmick > 0), axis=1).astype(np.float32)

        for name, arr in (
            ("move_slot", np.maximum(moves, 0)),
            ("switch_row", switch_rows),
            ("is_move", kind == 0),
            ("is_switch", kind == 1),
            ("action_flags", flags),
            ("preview_order", preview),
        ):
            self.register_buffer(name, torch.as_tensor(arr), persistent=False)

    def forward(self, obs: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        layout = self.layout
        bsz = obs.shape[0]
        fields = obs[:, EMPTY * layout.row : layout.width]
        rows = obs[:, : EMPTY * layout.row].reshape(bsz, EMPTY, layout.row)
        active = obs[:, layout.width : layout.width + 2 * SINGLES_ACTIVE].to(dtype=torch.long)
        extras = obs[:, layout.width + 2 * SINGLES_ACTIVE :].reshape(bsz, EMPTY, ROW_EXTRAS)

        move_rows = rows[:, :, layout.move_at :].reshape(bsz, EMPTY, MOVES, layout.move_step)
        move_extras = extras[:, :, MON_EXTRAS:].reshape(bsz, EMPTY, MOVES, MOVE_EXTRAS)
        move_known = move_rows[:, :, :, :1]
        moves = self.move_encoder(torch.cat((move_rows, move_extras), dim=-1)) * move_known
        moves_mean = moves.mean(dim=2)
        moves_max = moves.masked_fill(move_known <= 0, -1e4).max(dim=2).values
        moves_max = moves_max * (move_known.sum(dim=2) > 0).to(obs.dtype)

        present = rows[:, :, :1]
        members = self.member_encoder(
            torch.cat((rows[:, :, : layout.move_at], extras[:, :, :MON_EXTRAS], moves_mean, moves_max), dim=-1)
        ) * present

        members_pad = torch.cat((members, torch.zeros_like(members[:, :1])), dim=1)
        moves_pad = torch.cat((moves, torch.zeros_like(moves[:, :1])), dim=1)

        own_active = _gather_rows(members_pad, active[:, 0])
        foe_active = _gather_rows(members_pad, active[:, 1])
        board = self.board(
            torch.cat(
                (
                    members[:, :ROSTER].mean(dim=1),
                    members[:, ROSTER:].mean(dim=1),
                    own_active,
                    foe_active,
                    fields,
                ),
                dim=1,
            )
        )

        # Score the 15 one-active battle actions
        actor_moves = _gather_rows(moves_pad, active[:, 0])[:, self.move_slot]
        actor_moves = actor_moves * self.is_move.reshape(1, -1, 1)

        # Target embedding: foe_active for moves, switch destination mon for switches, zero for pass
        switch_targets = members_pad[:, self.switch_row]  # (B, slot_size, W)
        foe_exp = foe_active[:, None, :].expand(-1, self.slot_size, -1)
        zero_exp = torch.zeros_like(foe_exp)
        target = torch.where(
            self.is_switch.reshape(1, -1, 1),
            switch_targets,
            torch.where(self.is_move.reshape(1, -1, 1), foe_exp, zero_exp),
        )
        flags = self.action_flags[None, :, :].expand(bsz, -1, -1)

        act_feat = self.action_encoder(
            torch.cat(
                (
                    own_active[:, None, :].expand(-1, self.slot_size, -1),
                    foe_exp,
                    actor_moves,
                    target,
                    board[:, None, :].expand(-1, self.slot_size, -1),
                    flags,
                ),
                dim=-1,
            )
        )
        battle_logits = self.action_score(act_feat).squeeze(-1)

        # Score the 120 bring-3 preview actions symmetrically in the two reserve slots
        if self.preview_head == "matchup":
            preview_logits = self._matchup_preview_logits(members, board, present[:, ROSTER:, 0], mask)
        else:
            prev_in = torch.cat((members[:, :ROSTER], board[:, None, :].expand(-1, ROSTER, -1)), dim=-1)
            prev_scores = self.preview_score(prev_in)  # (B, 6, 2): [:, :, 0]=lead, [:, :, 1]=reserve
            lead_s = prev_scores[:, self.preview_order[:, 0], 0]
            res1_s = prev_scores[:, self.preview_order[:, 1], 1]
            res2_s = prev_scores[:, self.preview_order[:, 2], 1]
            preview_logits = lead_s + res1_s + res2_s

        all_logits = torch.cat((battle_logits, preview_logits), dim=1)
        log_probs = _masked_logs(all_logits, mask)
        value = self.value(board).flatten().tanh()
        return log_probs, value

    def _matchup_preview_logits(self, members: torch.Tensor, board: torch.Tensor, foe_present: torch.Tensor,
                                mask: torch.Tensor) -> torch.Tensor:
        """Preview logits from (member, board, mean/max pairwise matchup vs the opponent's six).

        Computed only for rows where a preview action is legal; other rows get zeros, which the mask removes.
        Invariant to the order of the opponent's rows.
        """
        bsz = members.shape[0]
        logits = members.new_zeros((bsz, self.preview_order.shape[0]))
        rows = torch.nonzero(mask[:, self.slot_size :].any(dim=1), as_tuple=True)[0]
        if rows.numel() == 0:
            return logits
        own, foe = members[rows, :ROSTER], members[rows, ROSTER:]
        pair = self.matchup_pair(torch.cat((
            own[:, :, None, :].expand(-1, -1, ROSTER, -1),
            foe[:, None, :, :].expand(-1, ROSTER, -1, -1),
        ), dim=-1))  # (R, 6 own, 6 foe, W)
        seen = foe_present[rows][:, None, :, None].to(pair.dtype)
        pair_mean = (pair * seen).sum(dim=2) / seen.sum(dim=2).clamp(min=1.0)
        any_seen = (seen.sum(dim=2) > 0).to(pair.dtype)
        pair_max = pair.masked_fill(seen <= 0, -1e4).max(dim=2).values * any_seen
        prev_in = torch.cat((own, board[rows, None, :].expand(-1, ROSTER, -1), pair_mean, pair_max), dim=-1)
        prev_scores = self.preview_score(prev_in)
        scored = (prev_scores[:, self.preview_order[:, 0], 0] + prev_scores[:, self.preview_order[:, 1], 1]
                  + prev_scores[:, self.preview_order[:, 2], 1])
        return logits.index_put((rows,), scored)


# --- Canonical semantic action codec (meaning-based, independent of raw library indices) ---

def _base_species_id(species: object) -> str:
    sid = _norm_id(species)
    if sid in ("aegislashblade", "aegislashshield"):
        return "aegislash"
    if sid in ("palafinhero", "palafinzero"):
        return "palafin"
    if sid.startswith("mimikyu"):
        return "mimikyu"
    for suf in ("megax", "megay", "megaz", "mega"):
        if sid.endswith(suf) and len(sid) > len(suf) + 2:
            return sid[: -len(suf)]
    return sid


def semantic_legal_actions_from_pikapro(
    mask: np.ndarray,
    table: dict[str, Any],
    view: Any,
    *,
    slot_size: int = 15,
) -> dict[str, set[Any]]:
    """Map Pikapro legal mask bits into canonical semantic action sets (by move/species meaning)."""
    legal_idx = np.flatnonzero(mask)
    moves: set[tuple[str, bool]] = set()
    switches: set[str] = set()
    previews: set[tuple[str, tuple[str, str]]] = set()
    has_pass = False

    row_to_mon = {mon.row: mon for mon in view.team.values()}
    own_act = getattr(view, "active_pokemon", None)
    if own_act is None:
        all_act = getattr(view, "all_active_pokemons", ())
        if all_act:
            own_act = all_act[0]
    slot_to_move_id: dict[int, str] = {}
    if own_act is not None:
        for mv in own_act.moves.values():
            slot_to_move_id[int(mv.slot)] = _norm_id(getattr(mv, "id", getattr(mv, "name", "")))

    kind = table["kind"]
    move_slot = table["move_slot"]
    gimmick = table["gimmick"]
    switch_arr = table["switch"]
    preview_orders = table["preview_orders"]

    for idx in legal_idx:
        k = int(kind[idx])
        if k == 0:
            ms = int(move_slot[idx])
            mid = slot_to_move_id.get(ms, f"slot{ms}")
            moves.add((mid, bool(int(gimmick[idx]) > 0)))
        elif k == 1:
            row = int(switch_arr[idx])
            mon = row_to_mon.get(row)
            sp = _base_species_id(mon.species) if mon is not None else f"row{row}"
            switches.add(sp)
        elif k == 2:
            has_pass = True
        elif k == 3:
            p_idx = int(table["preview"][idx])
            lead_r, r1, r2 = (int(x) for x in preview_orders[p_idx])
            sp_lead = _base_species_id(row_to_mon[lead_r].species) if lead_r in row_to_mon else f"row{lead_r}"
            sp_r1 = _base_species_id(row_to_mon[r1].species) if r1 in row_to_mon else f"row{r1}"
            sp_r2 = _base_species_id(row_to_mon[r2].species) if r2 in row_to_mon else f"row{r2}"
            res_pair = tuple(sorted((sp_r1, sp_r2)))
            previews.add((sp_lead, (res_pair[0], res_pair[1])))

    return {
        "moves": moves,
        "switches": switches,
        "previews": previews,
        "pass": {True} if has_pass else set(),
    }


def semantic_legal_actions_from_showdown(req: dict[str, Any]) -> dict[str, set[Any]]:
    """Map a Showdown Singles |request| JSON object into canonical semantic action sets."""
    moves: set[tuple[str, bool]] = set()
    switches: set[str] = set()
    previews: set[tuple[str, tuple[str, str]]] = set()
    has_pass = False

    if not req or req.get("wait"):
        return {"moves": moves, "switches": switches, "previews": previews, "pass": set()}

    side_mons = req.get("side", {}).get("pokemon") or []
    side_species = [_base_species_id(m.get("details", "").split(",")[0]) for m in side_mons]

    if req.get("teamPreview"):
        n = len(side_species)
        for lead in range(n):
            for i in range(n):
                if i == lead:
                    continue
                for j in range(i + 1, n):
                    if j == lead:
                        continue
                    res_pair = tuple(sorted((side_species[i], side_species[j])))
                    previews.add((side_species[lead], (res_pair[0], res_pair[1])))
        return {"moves": moves, "switches": switches, "previews": previews, "pass": set()}

    force_switch = req.get("forceSwitch")
    if isinstance(force_switch, list) and any(force_switch):
        for m, sp in zip(side_mons, side_species, strict=True):
            if not m.get("active") and not str(m.get("condition", "")).endswith(" fnt"):
                switches.add(sp)
        return {"moves": moves, "switches": switches, "previews": previews, "pass": set()}

    active_list = req.get("active") or []
    if active_list:
        act = active_list[0] or {}
        can_mega = bool(act.get("canMegaEvo"))
        # Only confirmed ``trapped`` disables switching; ``maybeTrapped`` keeps switches legal in CTS so
        # unrevealed abilities like Shadow Tag are not leaked before a switch attempt.
        trapped = bool(act.get("trapped"))
        for mv in act.get("moves") or []:
            if mv.get("disabled"):
                continue
            mid = _norm_id(mv.get("id") or mv.get("move") or "")
            if mid == "struggle":
                has_pass = True
                continue
            moves.add((mid, False))
            if can_mega:
                moves.add((mid, True))
        if not trapped:
            for m, sp in zip(side_mons, side_species, strict=True):
                if not m.get("active") and not str(m.get("condition", "")).endswith(" fnt"):
                    switches.add(sp)
    return {"moves": moves, "switches": switches, "previews": previews, "pass": {True} if has_pass else set()}
