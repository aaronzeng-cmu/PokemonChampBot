"""Resolve and load trained Singles MaskablePPO checkpoints (including pre-V3 zero-init embeddings)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from sb3_contrib import MaskablePPO
from stable_baselines3.common.save_util import load_from_zip_file

RL_CHECKPOINTS_DIR_SINGLES = Path("models/rl_checkpoints_singles")
DEFAULT_BEST_MODEL = RL_CHECKPOINTS_DIR_SINGLES / "best_model.zip"

_PRE_V3_ZERO_INIT_SUFFIXES = (
    "within_frame_position_embedding.weight",
    "frame_age_embedding.weight",
)


def resolve_rl_checkpoint(path: Path | None = None) -> Path:
    if path is not None:
        ckpt = path if path.suffix == ".zip" else path.with_suffix(".zip")
        if not ckpt.is_file():
            raise FileNotFoundError(f"RL checkpoint not found: {ckpt}")
        return ckpt
    if DEFAULT_BEST_MODEL.is_file():
        return DEFAULT_BEST_MODEL
    candidates = sorted(RL_CHECKPOINTS_DIR_SINGLES.glob("best_wr*.zip"))
    if not candidates:
        raise FileNotFoundError(
            f"No RL checkpoints in {RL_CHECKPOINTS_DIR_SINGLES} "
            "(expected best_model.zip or best_wr*.zip)"
        )
    return candidates[-1]


def load_singles_rl_checkpoint(path: Path | str, *, device: str = "cpu") -> MaskablePPO:
    """Load a Singles MaskablePPO checkpoint, cleanly handling pre-V3 zero-initialized embeddings."""
    ckpt = str(path)
    try:
        return MaskablePPO.load(ckpt, device=device)
    except ValueError as err:
        if "parameter group" not in str(err):
            raise
        data, params, _ = load_from_zip_file(ckpt, device=device)
        assert data is not None and params is not None and "policy" in params
        model = MaskablePPO(
            policy=data["policy_class"],
            env=None,
            device=device,
            _init_setup_model=False,
        )
        model.__dict__.update(data)
        model._setup_model()
        incompatible = model.policy.load_state_dict(params["policy"], strict=False)
        unexpected = list(incompatible.unexpected_keys)
        bad_missing = [
            k for k in incompatible.missing_keys
            if not any(k.endswith(sfx) for sfx in _PRE_V3_ZERO_INIT_SUFFIXES)
        ]
        if unexpected or bad_missing:
            raise RuntimeError(
                f"Refusing partial RL restore for {ckpt}: missing={bad_missing}, unexpected={unexpected}"
            ) from err
        # Confirm newly added V3 embeddings remain strictly zero so pre-V3 logits reproduce identically.
        sd = model.policy.state_dict()
        for k in incompatible.missing_keys:
            if float(sd[k].abs().max()) != 0.0:
                raise RuntimeError(f"Pre-V3 compatibility embedding {k} is non-zero")
        return model
