"""Semantic action heads: move-id / switch / pass + target + modifier."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn

from poke_env.battle.move import Move
from poke_env.data import GenData
from poke_env.data import to_id_str

from src.doubles.battle.move_order import decode_move_action_index
from src.doubles.data.action_space_spec import (
    ACTION_PASS,
    ACTION_UNKNOWN,
    TARGET_ALLY_SLOT_A,
    TARGET_ALLY_SLOT_B,
    TARGET_DEFAULT,
    TARGET_OPP_SLOT_A,
    TARGET_OPP_SLOT_B,
)
from src.core.data.roster_profile import roster_species_key
from src.core.data.state_tokenizer import (
    FIELD_MOVE_START,
    FIELD_SPECIES,
    N_TOKENS,
    TOKEN_OUR_ACTIVE,
    TOKEN_OUR_BENCH,
)
from src.core.data.typed_vocab import load_typed_vocab, reverse_typed_vocab

# Version 3 removes ordinal/hash identity scalars from the dense candidate
# vector.  Species and move IDs are carried separately and consumed by learned
# categorical embeddings in ``SemanticActionEncoder``.
SEMANTIC_ACTION_SCHEMA_VERSION = 3

# These are intentionally stable and independent of the order in poke-env's
# enums.  A candidate therefore keeps its mechanics when a server/library
# changes enum numbering.
TYPE_NAMES = (
    "normal", "fire", "water", "electric", "grass", "ice", "fighting",
    "poison", "ground", "flying", "psychic", "bug", "rock", "ghost",
    "dragon", "dark", "steel", "fairy", "stellar",
)
CATEGORY_NAMES = ("physical", "special", "status")
TARGET_PATTERN_NAMES = (
    "self", "ally", "foe", "all", "field", "side", "random", "unknown",
)

# Candidate vector layout.  Keep this exported so policy and Q heads can share
# one encoder without relying on an implicit slice convention.
SEMANTIC_FEATURE_NAMES = (
    "kind_pass", "kind_switch", "kind_move",
    "actor_slot_a", "actor_slot_b",
    "target_default", "target_ally_a", "target_ally_b", "target_foe_a", "target_foe_b",
    "modifier_normal", "modifier_mega", "modifier_tera",
    *(f"move_type_{name}" for name in TYPE_NAMES),
    *(f"move_category_{name}" for name in CATEGORY_NAMES),
    *(f"move_target_{name}" for name in TARGET_PATTERN_NAMES),
    "move_base_power", "move_accuracy", "move_priority", "move_crit_ratio", "move_expected_hits",
    "move_is_status", "move_is_protect", "move_is_spread", "move_self_switch",
    "move_force_switch", "move_heal", "move_weather", "move_terrain",
    *(f"species_type_{name}" for name in TYPE_NAMES),
    "species_hp", "species_atk", "species_def", "species_spa", "species_spd", "species_spe",
    "species_identity", "move_identity", "identity_known",
)
SEMANTIC_FEATURE_DIM = len(SEMANTIC_FEATURE_NAMES)

SEMANTIC_TARGET_DEFAULT = 0
SEMANTIC_TARGET_OPP_A = 1
SEMANTIC_TARGET_OPP_B = 2
SEMANTIC_TARGET_ALLY = 3
NUM_SEMANTIC_TARGETS = 4

SEMANTIC_MODIFIER_NORMAL = 0
SEMANTIC_MODIFIER_GIMMICK = 1
NUM_SEMANTIC_MODIFIERS = 2

PASS_TOKEN = "pass"
SWITCH_PREFIX = "switch_"
MOVE_ACTION_START = 7


def _enum_name(value: object, default: str = "unknown") -> str:
    name = getattr(value, "name", None)
    if name:
        return str(name).casefold()
    text = str(value or "").casefold()
    # poke-env renders enums as ``TYPE (pokemon type)``.  The first token is
    # the stable semantic name we want, not the presentation suffix.
    return text.split(" ", 1)[0].strip() or default


def _one_hot(values: list[float], offset: int, names: tuple[str, ...], value: str) -> None:
    try:
        values[offset + names.index(value)] = 1.0
    except ValueError:
        pass


@lru_cache(maxsize=1)
def _gen9_data() -> GenData:
    return GenData.from_gen(9)


@lru_cache(maxsize=2048)
def move_mechanics(move_id: str, gen: int = 9) -> dict[str, object]:
    """Return JSON-safe mechanics for one move, with an unknown-safe fallback."""
    mid = to_id_str(move_id)
    if not mid:
        return {
            "id": "",
            "type": "unknown",
            "category": "status",
            "target": "unknown",
            "base_power": 0.0,
            "accuracy": 0.0,
            "priority": 0.0,
            "crit_ratio": 0.0,
            "expected_hits": 1.0,
            "is_status": True,
            "is_protect": False,
            "is_spread": False,
            "self_switch": False,
            "force_switch": False,
            "heal": 0.0,
            "weather": "",
            "terrain": "",
        }
    try:
        move = Move(mid, gen=gen)
    except Exception:
        move = None
    if move is None:
        raw = _gen9_data().moves.get(mid, {})
        category = str(raw.get("category", "Status")).casefold()
        move_type = to_id_str(str(raw.get("type", ""))) or "unknown"
        target = to_id_str(str(raw.get("target", ""))) or "unknown"
        raw_accuracy = raw.get("accuracy")
        if isinstance(raw_accuracy, bool):
            raw_accuracy = 1.0 if raw_accuracy else 0.0
        elif isinstance(raw_accuracy, (int, float)):
            raw_accuracy = float(raw_accuracy)
            if raw_accuracy > 1.0:
                raw_accuracy /= 100.0
        else:
            raw_accuracy = 0.0
        return {
            "id": mid,
            "type": move_type,
            "category": category,
            "target": target,
            "base_power": float(raw.get("basePower") or 0.0),
            "accuracy": float(raw_accuracy),
            "priority": float(raw.get("priority") or 0.0),
            "crit_ratio": float(raw.get("critRatio") or 0.0),
            "expected_hits": 1.0,
            "is_status": category == "status",
            "is_protect": mid in {"protect", "detect", "wideguard", "quickguard", "banefulbunker", "spikyshield"},
            "is_spread": target in {
                "all",
                "alladjacent",
                "alladjacentfoes",
                "foeside",
                "all_adjacent",
                "all_adjacent_foes",
                "foe_side",
            },
            "self_switch": False,
            "force_switch": False,
            "heal": 0.0,
            "weather": "",
            "terrain": "",
        }
    accuracy = getattr(move, "accuracy", 0.0)
    accuracy = float(accuracy) if isinstance(accuracy, (int, float)) else 0.0
    if accuracy > 1.0:
        accuracy /= 100.0
    category = _enum_name(getattr(move, "category", "status"))
    move_type = _enum_name(getattr(move, "type", "unknown"))
    target = _enum_name(getattr(move, "deduced_target", getattr(move, "target", "unknown")))
    spread_targets = {
        "all",
        "all_adjacent",
        "all_adjacent_foes",
        "alladjacent",
        "alladjacentfoes",
        "foe_side",
        "foeside",
        "random_normal",
        "randomnormal",
    }
    return {
        "id": mid,
        "type": to_id_str(move_type) or "unknown",
        "category": category if category in CATEGORY_NAMES else "status",
        "target": to_id_str(target) or "unknown",
        "base_power": float(getattr(move, "base_power", 0) or 0),
        "accuracy": accuracy,
        "priority": float(getattr(move, "priority", 0) or 0),
        "crit_ratio": float(getattr(move, "crit_ratio", 0) or 0),
        "expected_hits": float(getattr(move, "expected_hits", 1) or 1),
        "is_status": category == "status",
        "is_protect": bool(getattr(move, "is_protect_move", False)),
        "is_spread": target in spread_targets,
        "self_switch": bool(getattr(move, "self_switch", False)),
        "force_switch": bool(getattr(move, "force_switch", False)),
        "heal": float(getattr(move, "heal", 0) or 0),
        "weather": to_id_str(str(getattr(move, "weather", "") or "")),
        "terrain": to_id_str(str(getattr(move, "terrain", "") or "")),
    }


@lru_cache(maxsize=2048)
def species_mechanics(species_id: str, gen: int = 9) -> dict[str, object]:
    """Return normalized base stats and type information for a species/forme."""
    sid = to_id_str(species_id)
    raw = _gen9_data().pokedex.get(sid, {}) if sid else {}
    if not raw and sid:
        # Battle-only formes often have no direct entry. Prefer their base
        # species profile rather than returning an all-zero mechanics vector.
        base_sid = roster_species_key(sid)
        raw = _gen9_data().pokedex.get(base_sid, {})
    types = [to_id_str(str(value)) for value in (raw.get("types") or [])][:2]
    stats = raw.get("baseStats") or {}
    return {
        "id": sid,
        "types": types,
        "base_stats": {
            name: float(stats.get(name) or 0.0)
            for name in ("hp", "atk", "def", "spa", "spd", "spe")
        },
    }


def _target_pattern(move_profile: dict[str, object]) -> str:
    # poke-env has used both snake_case and camelCase target names over time.
    # Normalize once so spread moves never fall through to ``unknown``.
    import re

    target = re.sub(r"[^a-z0-9]", "", str(move_profile.get("target") or "unknown").casefold())
    if target == "self":
        return "self"
    if target in {"all", "alladjacent", "alladjacentfoes"}:
        return "all"
    # Side-wide effects (including ``foeSide``) are distinct from a
    # single-target foe.  Check this before the broader ``foe`` substring.
    if "side" in target:
        return "side"
    if "ally" in target:
        return "ally"
    if "foe" in target or target in {"normal", "randomnormal"}:
        return "foe"
    if "random" in target:
        return "random"
    if target in {"field", "terrain", "weather"}:
        return "field"
    return "unknown"


def semantic_feature_vector(
    *,
    kind: str,
    actor_slot: int = 0,
    target_offset: int = TARGET_DEFAULT,
    move_id: str = "",
    species_id: str = "",
    mega: bool = False,
    terastallize: bool = False,
    vocab: dict[str, dict[str, int]] | None = None,
) -> np.ndarray:
    """Build the shared fixed-width mechanics vector for a candidate action."""
    values = [0.0] * SEMANTIC_FEATURE_DIM
    cursor = 0
    values[cursor + {"pass": 0, "switch": 1, "move": 2}.get(kind, 0)] = 1.0
    cursor += 3
    if actor_slot in (0, 1):
        values[cursor + actor_slot] = 1.0
    cursor += 2
    target_map = {
        TARGET_DEFAULT: 0,
        TARGET_ALLY_SLOT_A: 1,
        TARGET_ALLY_SLOT_B: 2,
        TARGET_OPP_SLOT_A: 3,
        TARGET_OPP_SLOT_B: 4,
    }
    values[cursor + target_map.get(target_offset, 0)] = 1.0
    cursor += 5
    modifier = 2 if terastallize else 1 if mega else 0
    values[cursor + modifier] = 1.0
    cursor += 3

    move_profile = move_mechanics(move_id)
    _one_hot(values, cursor, TYPE_NAMES, str(move_profile["type"]))
    cursor += len(TYPE_NAMES)
    _one_hot(values, cursor, CATEGORY_NAMES, str(move_profile["category"]))
    cursor += len(CATEGORY_NAMES)
    _one_hot(values, cursor, TARGET_PATTERN_NAMES, _target_pattern(move_profile))
    cursor += len(TARGET_PATTERN_NAMES)
    values[cursor : cursor + 5] = [
        min(1.0, float(move_profile["base_power"]) / 250.0),
        min(1.0, float(move_profile["accuracy"])),
        max(-1.0, min(1.0, float(move_profile["priority"]) / 7.0)),
        min(1.0, float(move_profile["crit_ratio"]) / 4.0),
        min(1.0, float(move_profile["expected_hits"]) / 5.0),
    ]
    cursor += 5
    values[cursor : cursor + 8] = [
        float(bool(move_profile["is_status"])),
        float(bool(move_profile["is_protect"])),
        float(bool(move_profile["is_spread"])),
        float(bool(move_profile["self_switch"])),
        float(bool(move_profile["force_switch"])),
        min(1.0, abs(float(move_profile["heal"]))),
        float(bool(move_profile["weather"])),
        float(bool(move_profile["terrain"])),
    ]
    cursor += 8

    species_profile = species_mechanics(species_id)
    for type_name in species_profile["types"]:
        _one_hot(values, cursor, TYPE_NAMES, type_name)
    cursor += len(TYPE_NAMES)
    stats = species_profile["base_stats"]
    values[cursor : cursor + 6] = [
        min(1.0, float(stats[name]) / 255.0)
        for name in ("hp", "atk", "def", "spa", "spd", "spe")
    ]
    cursor += 6
    # Identity is intentionally *not* represented by a scalar.  A normalized
    # ID/hash imposes an arbitrary ordinal geometry (e.g. species 2 being
    # "closer" to species 3).  The two slots remain in the fixed-width vector
    # for artifact compatibility and are zero; the categorical IDs below are
    # consumed by ``SemanticActionEncoder`` embeddings.
    species_key = roster_species_key(species_id) if species_id else ""
    move_key = to_id_str(move_id)
    values[cursor] = 0.0
    values[cursor + 1] = 0.0
    values[cursor + 2] = float(bool(species_key or move_key))
    return np.asarray(values, dtype=np.float32)


@dataclass(frozen=True)
class SemanticCandidate:
    """A flat action plus its resolved semantic/mechanics representation."""

    action_id: int
    flat_index: int
    kind: str
    actor_slot: int
    target_offset: int = TARGET_DEFAULT
    move_id: str = ""
    species_id: str = ""
    mega: bool = False
    terastallize: bool = False
    species_vocab_id: int = 0
    move_vocab_id: int = 0
    features: np.ndarray | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": SEMANTIC_ACTION_SCHEMA_VERSION,
            "action_id": self.action_id,
            "flat_index": self.flat_index,
            "kind": self.kind,
            "actor_slot": self.actor_slot,
            "target_offset": self.target_offset,
            "move_id": self.move_id,
            "species_id": self.species_id,
            "mega": self.mega,
            "terastallize": self.terastallize,
            "species_vocab_id": self.species_vocab_id,
            "move_vocab_id": self.move_vocab_id,
            "features": self.features.tolist() if self.features is not None else None,
        }


def semantic_candidate_from_flat(
    flat_idx: int,
    *,
    move_ids: list[str] | tuple[str, ...] = (),
    species_id: str = "",
    switch_species: str = "",
    actor_slot: int = 0,
    vocab: dict[str, dict[str, int]] | None = None,
) -> SemanticCandidate:
    """Resolve one canonical flat action into a mechanics-aware candidate."""
    flat_idx = int(flat_idx)
    if flat_idx == ACTION_UNKNOWN:
        kind, target_offset = "pass", TARGET_DEFAULT
        action_id = ACTION_UNKNOWN
        move_id = ""
        candidate_species = species_id
        mega = terastallize = False
    elif flat_idx == ACTION_PASS:
        kind, target_offset = "pass", TARGET_DEFAULT
        action_id = ACTION_PASS
        move_id = ""
        candidate_species = species_id
        mega = terastallize = False
    elif 1 <= flat_idx <= 6:
        kind, target_offset = "switch", TARGET_DEFAULT
        action_id = flat_idx
        move_id = ""
        candidate_species = switch_species
        mega = terastallize = False
    else:
        move_slot, target_offset, mega, terastallize = decode_move_action_index(flat_idx)
        kind = "move"
        move_id = to_id_str(move_ids[move_slot - 1]) if 0 < move_slot <= len(move_ids) else ""
        candidate_species = species_id
        action_id = flat_idx
    species_key = roster_species_key(candidate_species) if candidate_species else ""
    move_key = to_id_str(move_id)
    species_vocab_id = int((vocab or {}).get("species", {}).get(species_key, 0))
    move_vocab_id = int((vocab or {}).get("move", {}).get(move_key, 0))
    features = semantic_feature_vector(
        kind=kind,
        actor_slot=actor_slot,
        target_offset=target_offset,
        move_id=move_id,
        species_id=candidate_species,
        mega=mega,
        terastallize=terastallize,
        vocab=vocab,
    )
    return SemanticCandidate(
        action_id=action_id,
        flat_index=flat_idx,
        kind=kind,
        actor_slot=actor_slot,
        target_offset=target_offset,
        move_id=move_id,
        species_id=to_id_str(candidate_species),
        mega=mega,
        terastallize=terastallize,
        features=features,
        species_vocab_id=species_vocab_id,
        move_vocab_id=move_vocab_id,
    )


def semantic_candidate_from_view(
    view,
    side: str,
    suffix: str,
    flat_idx: int,
    *,
    vocab: dict[str, dict[str, int]] | None = None,
) -> SemanticCandidate:
    """Resolve a canonical action using a parsed first-person log view."""
    actor_slot = 0 if suffix == "a" else 1
    mon = getattr(view, "mons", {}).get(f"{side}{suffix}")
    from src.core.data.move_utils import canonical_move_list

    move_ids = canonical_move_list(list(getattr(mon, "moves", []) or []))
    species = str(getattr(mon, "species", "") or "")
    switch_species = ""
    if 1 <= int(flat_idx) <= 6:
        roster = getattr(view, "team_roster", {}).get(side, [])
        index = int(flat_idx) - 1
        if index < len(roster):
            switch_species = str(roster[index])
    return semantic_candidate_from_flat(
        flat_idx,
        move_ids=move_ids,
        species_id=species,
        switch_species=switch_species,
        actor_slot=actor_slot,
        vocab=vocab,
    )


def semantic_candidate_from_tokens(
    tokens: np.ndarray | torch.Tensor,
    flat_idx: int,
    *,
    actor_slot: int,
    vocab_path: str | Path | None = None,
    roster_species: list[str] | tuple[str, ...] | None = None,
) -> SemanticCandidate:
    """Resolve candidate identities from the newest token frame when typed IDs exist."""
    species, moves, vocab, reverse, frame = _token_candidate_context(
        tokens,
        actor_slot=actor_slot,
        vocab_path=vocab_path,
    )
    switch_species = _switch_species_for_action(
        int(flat_idx),
        frame=frame,
        roster_species=roster_species,
        reverse=reverse,
    )
    return semantic_candidate_from_flat(
        int(flat_idx),
        move_ids=moves,
        species_id=species,
        switch_species=switch_species,
        actor_slot=actor_slot,
        vocab=vocab,
    )


def _token_candidate_context(
    tokens: np.ndarray | torch.Tensor,
    *,
    actor_slot: int,
    vocab_path: str | Path | None,
) -> tuple[str, list[str], dict[str, dict[str, int]], dict[str, dict[int, str]], np.ndarray]:
    """Decode one token frame once before constructing all 107 candidates."""
    if actor_slot not in (0, 1):
        raise ValueError(f"actor_slot must be 0 or 1, got {actor_slot}")
    array = (
        tokens.detach().cpu().numpy()
        if isinstance(tokens, torch.Tensor)
        else np.asarray(tokens)
    )
    if array.ndim == 3:
        array = array[-1]
    if array.ndim != 2 or array.shape[0] < N_TOKENS:
        raise ValueError(f"Expected token frame [13, fields], got {tuple(array.shape)}")
    frame = array[-N_TOKENS:]
    resolved_vocab_path = str(Path(vocab_path).resolve()) if vocab_path else None
    vocab = load_typed_vocab(resolved_vocab_path) if resolved_vocab_path else {}
    reverse = reverse_typed_vocab(resolved_vocab_path) if resolved_vocab_path else {}
    active_row = frame[TOKEN_OUR_ACTIVE + actor_slot]
    species = reverse.get("species", {}).get(int(active_row[FIELD_SPECIES]), "")
    moves = [
        reverse.get("move", {}).get(int(active_row[FIELD_MOVE_START + offset]), "")
        for offset in range(4)
    ]
    return species, moves, vocab, reverse, frame


def _switch_species_for_action(
    flat_idx: int,
    *,
    frame: np.ndarray,
    roster_species: list[str] | tuple[str, ...] | None,
    reverse: dict[str, dict[int, str]],
) -> str:
    idx = int(flat_idx)
    if not 1 <= idx <= 6:
        return ""
    # Flat switch IDs are roster positions (1..6), not compact bench row
    # positions.  Prefer the stored full roster; old artifacts without it
    # retain a safe four-row fallback rather than silently remapping slot 5
    # or 6 to a different species.
    roster = list(roster_species or [])
    if idx <= len(roster):
        return str(roster[idx - 1])
    if idx <= 4:
        return reverse.get("species", {}).get(
            int(frame[TOKEN_OUR_BENCH + idx - 1, FIELD_SPECIES]), ""
        )
    return ""


def semantic_candidate_feature_matrix(
    tokens: np.ndarray | torch.Tensor,
    *,
    actor_slot: int,
    vocab_path: str | Path | None = None,
    action_size: int = 107,
    roster_species: list[str] | tuple[str, ...] | None = None,
) -> np.ndarray:
    """Return ``[action_size, SEMANTIC_FEATURE_DIM]`` candidate features.

    This is the bridge used by an opt-in candidate-centric policy head.  It
    intentionally leaves legality masking to the caller, so the same matrix
    can be consumed by BC, Q ranking, and simulator search.
    """
    if action_size < 1:
        raise ValueError("action_size must be positive")
    features, _species, _moves = semantic_candidate_feature_tensors(
        tokens,
        actor_slot=actor_slot,
        vocab_path=vocab_path,
        action_size=action_size,
        roster_species=roster_species,
    )
    return features


def semantic_candidate_feature_tensors(
    tokens: np.ndarray | torch.Tensor,
    *,
    actor_slot: int,
    vocab_path: str | Path | None = None,
    action_size: int = 107,
    roster_species: list[str] | tuple[str, ...] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return dense features plus categorical species/move IDs for a state.

    Keeping IDs beside (rather than inside) the dense vector lets callers use
    the same candidate matrix with a learned embedding table and makes the
    identity representation explicit in serialized training code.
    """
    species, moves, vocab, reverse, frame = _token_candidate_context(
        tokens,
        actor_slot=actor_slot,
        vocab_path=vocab_path,
    )
    candidates = [
        semantic_candidate_from_flat(
            action,
            move_ids=moves,
            species_id=species,
            switch_species=_switch_species_for_action(
                action,
                frame=frame,
                roster_species=roster_species,
                reverse=reverse,
            ),
            actor_slot=actor_slot,
            vocab=vocab,
        )
        for action in range(action_size)
    ]
    return (
        np.stack([candidate.features for candidate in candidates]).astype(np.float32, copy=False),
        np.asarray([candidate.species_vocab_id for candidate in candidates], dtype=np.int64),
        np.asarray([candidate.move_vocab_id for candidate in candidates], dtype=np.int64),
    )


class SemanticActionEncoder(nn.Module):
    """Shared candidate encoder for policy and transition-Q heads."""

    schema_version = SEMANTIC_ACTION_SCHEMA_VERSION

    def __init__(
        self,
        output_dim: int = 64,
        hidden_dim: int = 128,
        *,
        species_vocab_size: int = 4096,
        move_vocab_size: int = 4096,
        identity_embedding_dim: int = 16,
    ) -> None:
        super().__init__()
        self.output_dim = int(output_dim)
        self.input_dim = SEMANTIC_FEATURE_DIM
        self.species_vocab_size = max(1, int(species_vocab_size))
        self.move_vocab_size = max(1, int(move_vocab_size))
        self.identity_embedding_dim = max(1, int(identity_embedding_dim))
        self.species_embedding = nn.Embedding(
            self.species_vocab_size, self.identity_embedding_dim, padding_idx=0
        )
        self.move_embedding = nn.Embedding(
            self.move_vocab_size, self.identity_embedding_dim, padding_idx=0
        )
        self.network = nn.Sequential(
            nn.Linear(self.input_dim + 2 * self.identity_embedding_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, self.output_dim),
        )

    def forward(
        self,
        features: torch.Tensor,
        *,
        species_ids: torch.Tensor | None = None,
        move_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if features.shape[-1] != self.input_dim:
            raise ValueError(
                f"Expected semantic features width {self.input_dim}, got {features.shape[-1]}"
            )
        features = features.float()
        shape = features.shape[:-1]
        if species_ids is None:
            species_ids = torch.zeros(shape, dtype=torch.long, device=features.device)
        if move_ids is None:
            move_ids = torch.zeros(shape, dtype=torch.long, device=features.device)
        if species_ids.shape != shape or move_ids.shape != shape:
            raise ValueError("species_ids and move_ids must match candidate feature leading dimensions")
        species_ids = species_ids.to(device=features.device, dtype=torch.long).clamp(
            0, self.species_vocab_size - 1
        )
        move_ids = move_ids.to(device=features.device, dtype=torch.long).clamp(
            0, self.move_vocab_size - 1
        )
        identity = torch.cat(
            [self.species_embedding(species_ids), self.move_embedding(move_ids)], dim=-1
        )
        return self.network(torch.cat([features, identity], dim=-1))


@dataclass
class ActionVocabulary:
    """Maps pass, switch_1..switch_6, and Showdown move ids to head_action indices."""

    token_to_id: dict[str, int]
    id_to_token: dict[int, str]

    @classmethod
    def create(cls) -> ActionVocabulary:
        token_to_id = {PASS_TOKEN: ACTION_PASS}
        for i in range(1, 7):
            token_to_id[f"{SWITCH_PREFIX}{i}"] = i
        id_to_token = {v: k for k, v in token_to_id.items()}
        return cls(token_to_id=token_to_id, id_to_token=id_to_token)

    @property
    def vocab_size(self) -> int:
        return max(self.id_to_token) + 1 if self.id_to_token else MOVE_ACTION_START

    def ensure_move(self, move_id: str) -> int:
        mid = to_id_str(move_id)
        if not mid:
            return ACTION_PASS
        if mid in self.token_to_id:
            return self.token_to_id[mid]
        idx = max(self.id_to_token) + 1 if self.id_to_token else MOVE_ACTION_START
        if idx < MOVE_ACTION_START:
            idx = MOVE_ACTION_START
        self.token_to_id[mid] = idx
        self.id_to_token[idx] = mid
        return idx

    def token_for_id(self, action_id: int) -> str:
        return self.id_to_token.get(action_id, "")

    def is_move_action(self, action_id: int) -> bool:
        return action_id >= MOVE_ACTION_START

    def is_switch_action(self, action_id: int) -> bool:
        return 1 <= action_id <= 6

    def switch_index(self, action_id: int) -> int:
        return action_id

    def to_dict(self) -> dict:
        return {"token_to_id": self.token_to_id, "id_to_token": {str(k): v for k, v in self.id_to_token.items()}}

    @classmethod
    def from_dict(cls, data: dict) -> ActionVocabulary:
        id_to_token = {int(k): v for k, v in data.get("id_to_token", {}).items()}
        token_to_id = dict(data.get("token_to_id", {}))
        if not token_to_id and id_to_token:
            token_to_id = {v: k for k, v in id_to_token.items()}
        return cls(token_to_id=token_to_id, id_to_token=id_to_token)

    def save_json(self, path) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path) -> ActionVocabulary:
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


def log_offset_to_semantic_target(offset: int) -> int:
    if offset == TARGET_DEFAULT:
        return SEMANTIC_TARGET_DEFAULT
    if offset == TARGET_OPP_SLOT_A:
        return SEMANTIC_TARGET_OPP_A
    if offset == TARGET_OPP_SLOT_B:
        return SEMANTIC_TARGET_OPP_B
    if offset in (TARGET_ALLY_SLOT_A, TARGET_ALLY_SLOT_B):
        return SEMANTIC_TARGET_ALLY
    return SEMANTIC_TARGET_DEFAULT


def semantic_target_to_log_offsets(target_id: int) -> list[int]:
    if target_id == SEMANTIC_TARGET_DEFAULT:
        return [TARGET_DEFAULT]
    if target_id == SEMANTIC_TARGET_OPP_A:
        return [TARGET_OPP_SLOT_A]
    if target_id == SEMANTIC_TARGET_OPP_B:
        return [TARGET_OPP_SLOT_B]
    if target_id == SEMANTIC_TARGET_ALLY:
        return [TARGET_ALLY_SLOT_A, TARGET_ALLY_SLOT_B]
    return [TARGET_DEFAULT]


def flat_action_to_semantic(
    flat_idx: int,
    *,
    vocab: ActionVocabulary,
    move_name: str | None = None,
    target_offset: int | None = None,
    mega: bool = False,
    terastallize: bool = False,
) -> tuple[int, int, int]:
    """Convert legacy flat 0-106 label to (action_id, target_id, modifier_id)."""
    if flat_idx == ACTION_UNKNOWN:
        return ACTION_UNKNOWN, ACTION_UNKNOWN, ACTION_UNKNOWN
    if flat_idx == ACTION_PASS:
        return ACTION_PASS, ACTION_UNKNOWN, ACTION_UNKNOWN
    if 1 <= flat_idx <= 6:
        return flat_idx, ACTION_UNKNOWN, ACTION_UNKNOWN

    if move_name is None or target_offset is None:
        move_slot, target_offset, mega, terastallize = decode_move_action_index(flat_idx)
        if move_name is None:
            move_name = f"move{move_slot}"

    action_id = vocab.ensure_move(move_name)
    target_id = log_offset_to_semantic_target(target_offset)
    modifier_id = SEMANTIC_MODIFIER_GIMMICK if (mega or terastallize) else SEMANTIC_MODIFIER_NORMAL
    return action_id, target_id, modifier_id


def semantic_labels_for_slot(
    flat_idx: int,
    *,
    vocab: ActionVocabulary,
    view,
    side: str,
    suffix: str,
) -> tuple[int, int, int]:
    if flat_idx == ACTION_UNKNOWN:
        return ACTION_UNKNOWN, ACTION_UNKNOWN, ACTION_UNKNOWN
    if flat_idx == ACTION_PASS:
        return ACTION_PASS, ACTION_UNKNOWN, ACTION_UNKNOWN
    if 1 <= flat_idx <= 6:
        return flat_idx, ACTION_UNKNOWN, ACTION_UNKNOWN

    move_slot, target_offset, mega, tera = decode_move_action_index(flat_idx)
    mon = view.mons.get(f"{side}{suffix}") if view is not None else None
    moves = list(mon.moves) if mon and mon.moves else []
    move_name = moves[move_slot - 1] if 0 < move_slot <= len(moves) else f"move{move_slot}"
    return flat_action_to_semantic(
        flat_idx,
        vocab=vocab,
        move_name=move_name,
        target_offset=target_offset,
        mega=mega,
        terastallize=tera,
    )
