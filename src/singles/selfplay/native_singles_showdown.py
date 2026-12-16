"""Play a ``NativeSinglesPolicyV1`` checkpoint on a Pokemon Showdown server.

``NativeSinglesShowdownHandler`` is a ``pikapro.showdown.BattleHandler``: each battle room gets a
``pikapro.rl.ChannelSession`` for ``REGULATION.singles_format`` (closed team sheet, joint masks,
percent HP, as in training), and every decision encodes ``session.obs`` with
``SinglesSlotObservation`` and samples (or takes the argmax of) the policy's masked distribution.
A ``fixed_top3`` checkpoint keeps the training-time preview collapse to the first legal bring-3.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.doubles.selfplay.common import require
from src.singles.selfplay.native_singles_policy import NativeSinglesPolicyV1, SinglesSlotObservation


def apply_preview_mask_mode(mask: np.ndarray, slot_size: int, preview_mode: str) -> np.ndarray:
    """``fixed_top3``: collapse each preview row of ``mask`` (2-D) to its first legal bring-3 action.

    Same rule as ``scripts/selfplay_singles_train.py`` uses while training a ``fixed_top3`` arm.
    """
    if preview_mode != "fixed_top3":
        return mask
    out = mask.copy()
    is_prev = (~out[:, :slot_size].any(axis=1)) & out[:, slot_size:].any(axis=1)
    for r in np.flatnonzero(is_prev):
        first_legal = int(np.flatnonzero(out[r, slot_size:])[0]) + slot_size
        out[r, :] = False
        out[r, first_legal] = True
    return out


def load_native_singles_checkpoint(path: Path, fmt: str, device: str = "cpu"):
    """Rebuild the policy from a trainer ``final.pt`` (or ``latest/state.pt``) for ``fmt``.

    Returns ``(model, layout, slot_size, info)``; ``info`` carries the preview mode and hashes.
    """
    from pikapro.rl import ChannelSession, action_table

    from src.doubles.selfplay.common import parameter_hash
    from src.doubles.selfplay.pikapro_env import load_pikapro
    from src.doubles.selfplay.provenance import file_hash

    pk = load_pikapro()
    saved = torch.load(path, weights_only=False, map_location="cpu")
    cfg = saved["config"]
    require(str(cfg.get("format_id")) == fmt, f"{path} was trained for {cfg.get('format_id')}, not {fmt}")
    probe = ChannelSession(fmt, masks="joint")
    layout = SinglesSlotObservation.from_columns(probe.observation["columns"])
    slot_size = pk.ActionSpace(fmt).slot_size
    preview_head = str(cfg.get("preview_head", "additive"))  # checkpoints before the matchup head have none
    model = NativeSinglesPolicyV1(layout, action_table(fmt), slot_size, width=int(cfg["width"]),
                                  preview_head=preview_head).to(device).eval()
    model.load_state_dict(saved["model"], strict=True)
    info = {
        "checkpoint": str(path),
        "checkpoint_sha256": file_hash(path),
        "model_sha256": parameter_hash(model),
        "preview_mode": str(cfg.get("preview_mode", "learned")),
        "preview_head": preview_head,
        "cursor": saved.get("cursor"),
        "training_seed": cfg.get("seed"),
        "width": int(cfg["width"]),
    }
    return model, layout, slot_size, info


class NativeSinglesShowdownHandler:
    """pikapro.showdown BattleHandler driving a frozen NativeSinglesPolicyV1 from ChannelSession."""

    max_batch = 0

    def __init__(self, model, layout: SinglesSlotObservation, slot_size: int, format_id: str, username: str, *,
                 preview_mode: str = "learned", sampling: str = "sample", seed: int = 1,
                 log: list | None = None):
        require(sampling in ("sample", "greedy"), f"Unknown sampling mode {sampling}")
        self.model = model
        self.layout = layout
        self.slot_size = slot_size
        self.format_id = format_id
        self.username = username
        self.preview_mode = preview_mode
        self.sampling = sampling
        self.seed = int(seed)
        self.device = next(model.parameters()).device
        self.log = log if log is not None else []

    def supports(self, format_name: str) -> bool:
        return format_name.startswith(self.format_id)

    def open(self, room) -> None:
        from pikapro.rl import ChannelSession

        team = getattr(room, "team", None)
        reopened = getattr(room, "state", None) is not None
        stats = dict(room.state["stats"]) if reopened else {
            "decisions": 0, "invalid": 0, "unavailable": 0, "reopened": False, "decision_ms": [],
            "preview_choice": None, "preview_prob": None, "mask_fallbacks": 0,
        }
        stats["reopened"] = reopened
        room.state = {
            "session": ChannelSession(self.format_id, masks="joint", username=self.username, team=team),
            "rng": torch.Generator(device=self.device).manual_seed(self.seed),
            "request": None,
            "answered": False,
            "stats": stats,
        }

    def feed(self, room, lines: list[str]) -> bool:
        st = room.state
        session = st["session"]
        for line in lines:
            if line.startswith("|request|"):
                body = line[len("|request|"):]
                if body:
                    st["request"] = json.loads(body)
                    st["answered"] = False
                    session.feed(line)
                continue
            session.feed(line)
        req = st["request"]
        if req is None or req.get("wait") or st["answered"]:
            return False
        return bool(session.needs_action)

    def error(self, room, message: str) -> None:
        st = room.state
        if message.startswith("[Invalid choice]"):
            st["stats"]["invalid"] += 1
            st["answered"] = False
        elif message.startswith("[Unavailable choice]"):
            st["stats"]["unavailable"] += 1
            st["answered"] = False
        self.log.append({"room": room.id, "error": message})

    async def choose(self, rooms):
        return [self._choose(r) for r in rooms]

    def close(self, room) -> None:
        pass

    def summary(self, room) -> dict[str, Any]:
        if not getattr(room, "state", None):
            return {}
        stats = dict(room.state["stats"])
        ms = stats.pop("decision_ms", [])
        stats["decision_ms_p50"] = float(np.percentile(ms, 50)) if ms else None
        stats["decision_ms_p95"] = float(np.percentile(ms, 95)) if ms else None
        stats["unknown_lines"] = int(room.state["session"].unknown_count)
        return stats

    def _choose(self, room) -> str | None:
        st = room.state
        session = st["session"]
        req = st["request"]
        if req is None or req.get("wait") or not session.needs_action:
            return None
        require(not session.error and not session.unknown_names,
                f"ChannelSession error on {room.id}: err={session.error} unknown={session.unknown_names}")
        t0 = time.perf_counter()
        obs = self.layout.encode(np.asarray(session.obs, dtype=np.float32), session.view)
        raw_mask = np.asarray(session.mask, dtype=bool)
        mask = apply_preview_mask_mode(raw_mask[None, :], self.slot_size, self.preview_mode)[0]
        if not mask.any():
            st["stats"]["mask_fallbacks"] += 1
            return "default"
        with torch.no_grad():
            logs, val = self.model(
                torch.as_tensor(obs[None, :], device=self.device),
                torch.as_tensor(mask[None, :], device=self.device),
            )
            if self.sampling == "greedy":
                action = int(torch.argmax(logs[0]))
            else:
                action = int(torch.multinomial(logs[0].exp(), 1, generator=st["rng"]))
        command = session.choice(action)
        elapsed = time.perf_counter() - t0
        st["answered"] = True
        st["stats"]["decisions"] += 1
        st["stats"]["decision_ms"].append(1000.0 * elapsed)
        choice = command[len("/choose "):] if command.startswith("/choose ") else command
        if req.get("teamPreview"):
            st["stats"]["preview_choice"] = choice
            st["stats"]["preview_prob"] = float(logs[0, action].exp())
        return choice
