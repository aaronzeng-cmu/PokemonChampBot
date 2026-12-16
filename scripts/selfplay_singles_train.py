"""Resumable, OS-neutral native Pikapro league PPO trainer for Champions BSS Singles (NativeSinglesPolicyV1).

Reuses the proven self-play PPO + snapshot league + atomic checkpoint + exact cold-restart
architecture of ``scripts/selfplay_slot_v2_train.py``, adapted cleanly for one-active bring-3
Singles (``REGULATION.singles_format`` / ``championsbss``):
  - Uses ``SinglesSlotObservation`` and ``NativeSinglesPolicyV1`` (giving bring-3 preview decisions
    full GAE credit for the terminal game outcome).
  - Supports ``preview_mode``: ``'learned'`` (jointly trains bring-3 preview + battle policy) or
    ``'fixed_top3'`` (holds preview constant at deterministic lead+2 selection to isolate battle-policy
    gains, per ``docs/SELFPLAY.md`` Step 3).
  - Supports cohort-stratified sampling (``carryover_sample_prob``) between published human carryover
    pastes (``carryover_exact_indices``) and the separately labeled Season M-9 CBD cohort
    (``cbd_m9_synthetic_indices``).
  - Always plays closed-team-sheet (``ots=False``) matching Battle Stadium Singles rules.
"""
from __future__ import annotations

import argparse
import copy
import json
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
from pathlib import Path
import signal
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION  # noqa: E402
from src.doubles.selfplay.common import (  # noqa: E402
    gae,
    parameter_hash,
    require,
    restore_rng,
    rng_state,
    seed_runtime,
)
from src.doubles.selfplay.pikapro_env import load_pikapro  # noqa: E402
from src.doubles.selfplay.provenance import digest, file_hash, write_json  # noqa: E402
from src.singles.selfplay.native_singles_policy import (  # noqa: E402
    NativeSinglesPolicyV1,
    SinglesSlotObservation,
)
from src.singles.selfplay.native_singles_showdown import apply_preview_mask_mode  # noqa: E402

SINGLES_FORMAT = REGULATION.singles_format

DEFAULT_CONFIG = {
    "schema": "singles-native-ppo-v1",
    "regulation": REGULATION.code,
    "format_id": SINGLES_FORMAT,
    "seed": 2026120601,
    "width": 128,
    "threads": 8,
    "device": "cuda",
    "critic_warmup_rounds": 4,
    "ppo_rounds": 256,
    "games_per_round": 256,
    "ppo_epochs": 3,
    "ppo_minibatch": 512,
    "ppo_lr": 3e-4,
    "ppo_lr_min": 3e-5,
    "clip_ratio": 0.2,
    "value_coef": 0.5,
    "entropy_coef_start": 0.01,
    "entropy_coef_end": 0.001,
    "target_kl": 0.03,
    "max_grad_norm": 0.5,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "snapshot_every": 16,
    "max_snapshots": 24,
    "checkpoint_every": 32,
    "eval_checkpoint_every": 128,
    "max_wall_seconds": 82800,
    "wall_safety_margin_seconds": 180,
    "roster_path": f"data/{REGULATION.slug}/md_singles_train_roster_v1.json",
    "carryover_sample_prob": 0.50,
    "preview_mode": "learned",  # 'learned' or 'fixed_top3'
    "preview_head": "additive",  # 'additive' (original) or 'matchup' (pairwise matchup vs the opponent's six)
}


class _VectorStep:
    def __init__(self, raw, obs):
        self.raw, self.obs = raw, obs

    def __getattr__(self, item):
        return getattr(self.raw, item)


class _SinglesSlotVector:
    def __init__(self, env, layout: SinglesSlotObservation):
        self.env, self.layout = env, layout

    def reset(self, seed: int):
        step = self.env.reset(seed=seed)
        self.first_episode = step.episode.copy()
        return self._encode(step)

    def step(self, actions):
        return self._encode(self.env.step(actions))

    def take_errors(self):
        return self.env.take_errors()

    def _encode(self, step):
        features = np.zeros((*step.obs.shape[:2], self.layout.size), dtype=np.float32)
        new = step.needs_action & (step.episode == self.first_episode)[:, None]
        for lane, side in zip(*np.nonzero(new), strict=True):
            features[lane, side] = self.layout.encode(step.obs[lane, side], self.env.view(int(lane), int(side)))
        return _VectorStep(step, features)


def _sample_singles_matchups(
    rng: np.random.Generator,
    roster: list[list[str]],
    n_games: int,
    *,
    carry_indices: np.ndarray | None = None,
    cbd_indices: np.ndarray | None = None,
    carry_prob: float = 0.50,
) -> list[tuple[str, str]]:
    n_teams = len(roster)
    use_strat = (
        carry_indices is not None
        and cbd_indices is not None
        and len(carry_indices) >= 2
        and len(cbd_indices) >= 2
        and 0.0 < carry_prob < 1.0
    )
    pairs: list[tuple[str, str]] = []
    for _ in range(n_games):
        if use_strat:
            p0_pool = carry_indices if rng.random() < carry_prob else cbd_indices
            p1_pool = carry_indices if rng.random() < carry_prob else cbd_indices
            t0 = int(p0_pool[int(rng.integers(len(p0_pool)))])
            t1 = int(p1_pool[int(rng.integers(len(p1_pool)))])
            while t1 == t0:
                t1 = int(p1_pool[int(rng.integers(len(p1_pool)))])
        else:
            t0, t1 = rng.choice(n_teams, size=2, replace=False)
        perm0, perm1 = rng.permutation(6), rng.permutation(6)
        pairs.append(("]".join(roster[t0][i] for i in perm0), "]".join(roster[t1][i] for i in perm1)))
    return pairs


# When preview_mode == 'fixed_top3', collapse preview decisions to the single first legal bring-3 action.
# Shared with the Showdown player so evaluation applies exactly the training-time rule.
_apply_preview_mask_mode = apply_preview_mask_mode


def _preview_stats(lp: torch.Tensor, mask: np.ndarray, slot_size: int, stats: dict | None) -> None:
    """Append the learner's preview entropy (normalized by log #legal) and top probability per preview row.

    Read-only: draws no random numbers, so seeded training trajectories are unchanged.
    """
    if stats is None:
        return
    is_prev = (~mask[:, :slot_size].any(axis=1)) & mask[:, slot_size:].any(axis=1)
    n_legal = mask.sum(axis=1)
    rows = np.flatnonzero(is_prev & (n_legal > 1))
    if len(rows) == 0:
        return
    idx = torch.as_tensor(rows, device=lp.device)
    sub = lp[idx]
    m = torch.as_tensor(mask[rows], device=lp.device)
    ent = -(sub.exp() * sub.masked_fill(~m, 0)).sum(dim=1).cpu().numpy()
    stats.setdefault("preview_entropy_norm", []).extend((ent / np.log(n_legal[rows])).tolist())
    stats.setdefault("preview_maxprob", []).extend(sub.exp().max(dim=1).values.cpu().numpy().tolist())


def _gather(env, learner, opp, n_games: int, learner_sides: np.ndarray | None,
            seed: int, device: str, *, slot_size: int, preview_mode: str, stats: dict | None = None):
    last = env.reset(seed=seed)
    episodes = last.episode.copy()
    active = np.ones(n_games, dtype=bool)
    both = opp is None
    streams = [[[], []] for _ in range(n_games)]
    rewards = np.zeros((n_games, 2), dtype=np.int8)
    steps = 0
    n_capped = 0
    while active.any():
        require(steps < 512 and (last.episode[active] == episodes[active]).all(), "Active episode changed")
        lanes, sides = np.nonzero(last.needs_action & active[:, None])
        obs = last.obs[lanes, sides]
        mask = _apply_preview_mask_mode(last.masks[lanes, sides], slot_size, preview_mode)
        wire = np.full((n_games, 2), -1, dtype=np.int64)
        if both:
            with torch.inference_mode():
                lp, v = learner(torch.as_tensor(obs, device=device), torch.as_tensor(mask, device=device))
                chosen = torch.multinomial(lp.exp(), 1)
                acts = chosen.flatten().cpu().numpy()
                ologs = lp.gather(1, chosen).flatten().cpu().numpy()
                ovals = v.cpu().numpy()
                _preview_stats(lp, mask, slot_size, stats)
            wire[lanes, sides] = acts
            for i, (lane, side) in enumerate(zip(lanes, sides, strict=True)):
                streams[lane][side].append((obs[i], mask[i], acts[i], ologs[i], ovals[i]))
        else:
            is_l = sides == learner_sides[lanes]
            for flag, mdl in ((True, learner), (False, opp)):
                sel = np.flatnonzero(is_l == flag)
                if len(sel) == 0:
                    continue
                with torch.inference_mode():
                    lp, v = mdl(torch.as_tensor(obs[sel], device=device), torch.as_tensor(mask[sel], device=device))
                    chosen = torch.multinomial(lp.exp(), 1)
                    acts = chosen.flatten().cpu().numpy()
                    if flag:
                        ologs = lp.gather(1, chosen).flatten().cpu().numpy()
                        ovals = v.cpu().numpy()
                        _preview_stats(lp, mask[sel], slot_size, stats)
                wire[lanes[sel], sides[sel]] = acts
                if flag:
                    for k, idx in enumerate(sel):
                        streams[lanes[idx]][sides[idx]].append((obs[idx], mask[idx], acts[k], ologs[k], ovals[k]))
        last = env.step(wire)
        errors = env.take_errors()
        require(not errors, f"Native Singles engine error at env step {steps}: {list(errors)[:3]!r}")
        # A game that reaches the 200-turn cap (a mutual stall between two passive policies) ends as a draw for
        # both sides, as the evaluators score it. Seeded runs that never hit the cap are unchanged.
        capped = np.flatnonzero(active & last.truncated & ~last.terminated)
        if len(capped):
            rewards[capped] = 0
            active[capped] = False
            n_capped += len(capped)
            require(n_capped <= max(2, n_games // 50),
                    f"{n_capped} of {n_games} Native Singles games hit the turn cap in one round: policies are stalling")
        ended = np.flatnonzero(active & last.terminated)
        if len(ended):
            rewards[ended] = last.reward[ended]
            active[ended] = False
        steps += 1
    if stats is not None and n_capped:
        stats["turn_capped"] = stats.get("turn_capped", 0) + n_capped
    flat_s, flat_r = [], []
    for g in range(n_games):
        for s in ((0, 1) if both else (int(learner_sides[g]),)):
            if streams[g][s]:
                flat_s.append(streams[g][s])
                flat_r.append(int(rewards[g, s]))
    return flat_s, flat_r


def _build_batch(streams, rewards, cfg):
    advs, tgts = [], []
    for game, outcome in zip(streams, rewards, strict=True):
        n = len(game)
        a, t = gae(
            [0] * (n - 1) + [outcome],
            [float(st[4]) for st in game],
            [False] * (n - 1) + [True],
            cfg["gamma"],
            cfg["gae_lambda"],
        )
        advs.extend(a)
        tgts.extend(t)
    obs, mask, actions, logs, values = zip(*(st for game in streams for st in game), strict=True)
    adv = np.asarray(advs, dtype=np.float32)
    adv = (adv - adv.mean()) / max(float(adv.std()), 1e-8)
    return {
        "obs": np.stack(obs),
        "mask": np.stack(mask),
        "actions": np.asarray(actions, dtype=np.int64),
        "logs": np.asarray(logs, dtype=np.float32),
        "values": np.asarray(values, dtype=np.float32),
        "targets": np.asarray(tgts, dtype=np.float32),
        "advantages": adv,
    }


def _ppo_update(model, optimizer, batch, cfg, device: str, ent_coef: float, *, critic_only: bool = False):
    data = {k: torch.as_tensor(v, device=device) for k, v in batch.items()}
    n = len(data["actions"])
    mb = cfg["ppo_minibatch"]
    epochs = 2 if critic_only else cfg["ppo_epochs"]
    kls, vlosses, ents = [], [], []
    steps = 0
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        ekls = []
        for ids in perm.split(mb):
            if len(ids) < 32:
                continue
            mask = data["mask"][ids]
            lp, v = model(data["obs"][ids], mask)
            vloss = (v - data["targets"][ids]).square().mean()
            if critic_only:
                loss, kl_val, ent_val = vloss, 0.0, 0.0
            else:
                lg = lp.gather(1, data["actions"][ids, None]).flatten()
                ratio = (lg - data["logs"][ids]).exp()
                adv = data["advantages"][ids]
                clip = cfg["clip_ratio"]
                ploss = -torch.minimum(ratio * adv, ratio.clamp(1.0 - clip, 1.0 + clip) * adv).mean()
                ent = -(lp.exp() * lp.masked_fill(~mask, 0)).sum(dim=1).mean()
                loss = ploss + cfg["value_coef"] * vloss - ent_coef * ent
                with torch.no_grad():
                    delta = lg - data["logs"][ids]
                    kl_val = float((delta.exp() - 1.0 - delta).mean())
                ent_val = float(ent.detach())
            require(bool(torch.isfinite(loss)), "Nonfinite Singles PPO loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["max_grad_norm"], error_if_nonfinite=True)
            optimizer.step()
            steps += 1
            ekls.append(kl_val)
            vlosses.append(float(vloss.detach()))
            ents.append(ent_val)
        mkl = float(np.mean(ekls)) if ekls else 0.0
        kls.append(mkl)
        if not critic_only and mkl > cfg["target_kl"]:
            break
    model.eval()
    return {
        "steps": steps,
        "samples": n,
        "kl": float(np.mean(kls)) if kls else 0.0,
        "vloss": float(np.mean(vlosses)) if vlosses else 0.0,
        "entropy": float(np.mean(ents)) if ents else 0.0,
    }


def _atomic_save_checkpoint(
    out: Path, round_idx: int, model, optimizer, scheduler,
    snapshots, np_rng: np.random.Generator, cursor: dict, cfg: dict, round_log: list,
) -> Path:
    latest_dir = out / "latest"
    latest_dir.mkdir(parents=True, exist_ok=True)
    state_tmp = latest_dir / "state.pt.tmp"
    state_final = latest_dir / "state.pt"
    state_prev = latest_dir / "state.prev.pt"
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "torch_rng": rng_state(),
        "np_rng_state": np_rng.bit_generator.state,
        "snapshots": [s.state_dict() for s in snapshots],
        "cursor": cursor,
        "config": cfg,
    }
    torch.save(payload, state_tmp)
    if state_final.exists():
        os.replace(state_final, state_prev)
    os.replace(state_tmp, state_final)

    resume_meta = {
        "schema": "singles-native-resume-v1",
        "round": round_idx,
        "state_relpath": "state.pt",
        "state_path": str(state_final.resolve()),
        "state_sha256": file_hash(state_final),
        "model_sha256": parameter_hash(model),
        "cursor": cursor,
        "config_sha256": digest(cfg),
        "recent_rounds": round_log[-16:],
    }
    latest_tmp = latest_dir / "resume.json.tmp"
    resume_final = latest_dir / "resume.json"
    write_json(latest_tmp, resume_meta)
    os.replace(latest_tmp, resume_final)
    return resume_final


def _save_eval_weights(out: Path, round_idx: int, model, cursor: dict, cfg: dict) -> Path:
    """Milestone weights in the ``final.pt`` format, for out-of-band monitoring of a running tranche."""
    ckpts_dir = out / "checkpoints"
    ckpts_dir.mkdir(parents=True, exist_ok=True)
    tmp = ckpts_dir / f"round-{round_idx:06d}.pt.tmp"
    dst = ckpts_dir / f"round-{round_idx:06d}.pt"
    torch.save({"model": model.state_dict(), "cursor": dict(cursor), "config": cfg}, tmp)
    os.replace(tmp, dst)
    return dst


def _resolve_path(raw: str, base_dir: Path) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    for root in (base_dir, ROOT, Path.cwd()):
        cand = (root / p).resolve()
        if cand.exists():
            return cand
    return (base_dir / p).resolve()


def train(
    out: Path,
    cfg: dict,
    *,
    base_dir: Path = ROOT,
    pause_after_rounds: int | None = None,
    resume_from: Path | None = None,
) -> Path:
    started = time.perf_counter()
    pk = load_pikapro()
    from pikapro.rl import VecEnv, action_table

    if resume_from is not None:
        meta = json.loads(resume_from.read_text(encoding="utf-8"))
        rel = meta.get("state_relpath")
        cand = (resume_from.resolve().parent / rel) if rel else None
        state_path = cand if (cand is not None and cand.exists()) else Path(meta["state_path"])
        require(file_hash(state_path) == meta["state_sha256"], "Singles resume checkpoint hash mismatch")
        saved = torch.load(state_path, weights_only=False, map_location="cpu")
        cfg = saved["config"]
    else:
        saved = None

    fmt = str(cfg.get("format_id") or SINGLES_FORMAT)
    roster_path = _resolve_path(cfg["roster_path"], base_dir)
    roster_raw = json.loads(roster_path.read_text(encoding="utf-8"))
    packed_teams = roster_raw["packed_teams"] if isinstance(roster_raw, dict) else roster_raw
    roster = [t.split("]") for t in packed_teams]
    require(len(roster) >= 4 and all(len(r) == 6 for r in roster), "Invalid packed 6-mon Singles roster")

    carry_indices = (
        np.asarray(roster_raw["carryover_exact_indices"], dtype=np.int64)
        if isinstance(roster_raw, dict) and roster_raw.get("carryover_exact_indices")
        else None
    )
    cbd_indices = (
        np.asarray(roster_raw["cbd_m9_synthetic_indices"], dtype=np.int64)
        if isinstance(roster_raw, dict) and roster_raw.get("cbd_m9_synthetic_indices")
        else None
    )
    carry_prob = float(cfg.get("carryover_sample_prob", 0.50))
    preview_mode = str(cfg.get("preview_mode", "learned"))
    require(preview_mode in ("learned", "fixed_top3"), f"Unsupported preview_mode: {preview_mode}")

    options = {
        "threads": cfg["threads"],
        "masks": "joint",
        "opponent": "external",
        "reward": "terminal",
        "hp": "percent",
        "max_turns": 200,
        "spin_us": 0,
    }
    probe = VecEnv(fmt, n=1, teams=(("]".join(roster[0]), "]".join(roster[1])),), ots=False, **options)
    layout = SinglesSlotObservation.from_columns(probe.observation["columns"])
    slot_size = pk.ActionSpace(fmt).slot_size
    table = action_table(fmt)
    del probe

    device = cfg["device"]
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    seed_runtime(cfg["seed"])
    preview_head = str(cfg.get("preview_head", "additive"))
    model = NativeSinglesPolicyV1(layout, table, slot_size, width=cfg["width"], preview_head=preview_head).to(device).eval()
    ppo_opt = torch.optim.AdamW(model.parameters(), lr=cfg["ppo_lr"])
    ppo_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        ppo_opt, T_max=max(1, cfg["ppo_rounds"]), eta_min=cfg["ppo_lr_min"]
    )
    np_rng = np.random.default_rng(cfg["seed"] + 1)

    out.mkdir(parents=True, exist_ok=True)
    round_log: list[dict] = []

    if saved is not None:
        model.load_state_dict(saved["model"], strict=True)
        ppo_opt.load_state_dict(saved["optimizer"])
        ppo_sched.load_state_dict(saved["scheduler"])
        snapshots = []
        for sd in saved["snapshots"]:
            s = NativeSinglesPolicyV1(layout, table, slot_size, width=cfg["width"], preview_head=preview_head).to(device).eval()
            s.load_state_dict(sd, strict=True)
            for p in s.parameters():
                p.requires_grad_(False)
            snapshots.append(s)
        t_rng = dict(saved["torch_rng"])
        if torch.cuda.is_available() and t_rng.get("cuda"):
            if len(t_rng["cuda"]) != torch.cuda.device_count():
                torch.cuda.set_rng_state(t_rng["cuda"][0])
                t_rng["cuda"] = []
        restore_rng(t_rng)
        np_rng.bit_generator.state = saved["np_rng_state"]
        cursor = dict(saved["cursor"])
        start_round = cursor["rounds"]
    else:
        snapshots = [copy.deepcopy(model).eval()]
        for p in snapshots[0].parameters():
            p.requires_grad_(False)
        if cfg["critic_warmup_rounds"] > 0:
            copt = torch.optim.AdamW(model.value.parameters(), lr=1e-3)
            for wr in range(cfg["critic_warmup_rounds"]):
                pairs = _sample_singles_matchups(
                    np_rng, roster, cfg["games_per_round"],
                    carry_indices=carry_indices, cbd_indices=cbd_indices, carry_prob=carry_prob,
                )
                env = _SinglesSlotVector(VecEnv(fmt, n=len(pairs), teams=pairs, ots=False, **options), layout)
                streams, rewards = _gather(
                    env, model, None, len(pairs), None, cfg["seed"] + 100 + wr, device,
                    slot_size=slot_size, preview_mode=preview_mode,
                )
                del env
                batch = _build_batch(streams, rewards, cfg)
                _ppo_update(model, copt, batch, cfg, device, 0.0, critic_only=True)
        cursor = {"rounds": 0, "games": 0, "samples": 0, "steps": 0}
        start_round = 0

    n_rounds = cfg["ppo_rounds"]
    deadline = started + cfg["max_wall_seconds"] - cfg["wall_safety_margin_seconds"]
    ppo_t0 = time.perf_counter()
    rounds_this_session = 0
    paused = False
    wall_stopped = False
    signal_stopped = False

    def _on_term(_signum, _frame):
        nonlocal signal_stopped
        signal_stopped = True

    prev_sigterm = signal.signal(signal.SIGTERM, _on_term) if hasattr(signal, "SIGTERM") else None
    try:
        for r in range(start_round, n_rounds):
            if pause_after_rounds is not None and rounds_this_session >= pause_after_rounds:
                paused = True
                break
            if signal_stopped:
                break
            if time.perf_counter() >= deadline:
                wall_stopped = True
                break
            t0 = time.perf_counter()
            frac = r / max(n_rounds - 1, 1)
            ent_coef = cfg["entropy_coef_start"] + frac * (cfg["entropy_coef_end"] - cfg["entropy_coef_start"])
            use_league = (r % 2 == 1)
            opp_model = snapshots[int(np_rng.integers(len(snapshots)))] if use_league else None
            pairs = _sample_singles_matchups(
                np_rng, roster, cfg["games_per_round"],
                carry_indices=carry_indices, cbd_indices=cbd_indices, carry_prob=carry_prob,
            )
            sides = np_rng.integers(0, 2, size=len(pairs)) if use_league else None
            env = _SinglesSlotVector(VecEnv(fmt, n=len(pairs), teams=pairs, ots=False, **options), layout)
            pstats: dict = {}
            streams, rewards = _gather(
                env, model, opp_model, len(pairs), sides, cfg["seed"] + 10000 + r, device,
                slot_size=slot_size, preview_mode=preview_mode, stats=pstats,
            )
            del env
            batch = _build_batch(streams, rewards, cfg)
            info = _ppo_update(model, ppo_opt, batch, cfg, device, ent_coef, critic_only=False)
            ppo_sched.step()

            cursor["rounds"] = r + 1
            cursor["games"] += cfg["games_per_round"]
            cursor["samples"] += info["samples"]
            cursor["steps"] += info["steps"]
            rounds_this_session += 1
            rec = {
                "round": r + 1,
                "league": use_league,
                "samples": info["samples"],
                "steps": info["steps"],
                "kl": info["kl"],
                "vloss": info["vloss"],
                "entropy": info["entropy"],
                "winrate": float((np.asarray(rewards) + 1).mean() / 2),
                "seconds": time.perf_counter() - t0,
            }
            if pstats.get("preview_entropy_norm"):
                rec["preview_entropy_norm"] = float(np.mean(pstats["preview_entropy_norm"]))
                rec["preview_maxprob"] = float(np.mean(pstats["preview_maxprob"]))
            if pstats.get("turn_capped"):
                rec["turn_capped"] = int(pstats["turn_capped"])
                print(f"[singles-ppo] round {r+1}: {rec['turn_capped']} game(s) reached the turn cap, scored as draws",
                      flush=True)
            round_log.append(rec)
            with (out / "metrics.jsonl").open("a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec, separators=(",", ":")) + "\n")

            if (r + 1) % cfg["snapshot_every"] == 0:
                snap = copy.deepcopy(model).eval()
                for p in snap.parameters():
                    p.requires_grad_(False)
                if len(snapshots) < cfg["max_snapshots"]:
                    snapshots.append(snap)
                else:
                    idx = 1 + (((r + 1) // cfg["snapshot_every"] - 1) % (cfg["max_snapshots"] - 1))
                    snapshots[idx] = snap
            if (r + 1) % cfg["checkpoint_every"] == 0:
                _atomic_save_checkpoint(out, r + 1, model, ppo_opt, ppo_sched, snapshots, np_rng, cursor, cfg, round_log)
            eval_every = int(cfg.get("eval_checkpoint_every", 0) or 0)
            if eval_every > 0 and (r + 1) % eval_every == 0:
                _save_eval_weights(out, r + 1, model, cursor, cfg)
            if (r + 1) % 16 == 0 or (r + 1) == n_rounds:
                elapsed = time.perf_counter() - ppo_t0
                gph = 3600.0 * rounds_this_session * cfg["games_per_round"] / max(elapsed, 1e-6)
                prev_txt = (
                    f" prev_ent={rec['preview_entropy_norm']:.3f} prev_max={rec['preview_maxprob']:.3f}"
                    if "preview_entropy_norm" in rec else ""
                )
                print(
                    f"[singles-ppo] round {r+1:4d}/{n_rounds}: kl={info['kl']:.4f} vloss={info['vloss']:.4f} "
                    f"ent={info['entropy']:.3f}{prev_txt} gph={gph:,.0f} ({elapsed:.1f}s)",
                    flush=True,
                )
    finally:
        if prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)

    resume_path = _atomic_save_checkpoint(
        out, cursor["rounds"], model, ppo_opt, ppo_sched, snapshots, np_rng, cursor, cfg, round_log
    )
    if cursor["rounds"] == n_rounds:
        torch.save({"model": model.state_dict(), "cursor": cursor, "config": cfg}, out / "final.pt")

    session_seconds = time.perf_counter() - ppo_t0
    peak_gpu_mb = float(torch.cuda.max_memory_allocated() / (1024 ** 2)) if device == "cuda" else 0.0
    status = (
        "complete" if cursor["rounds"] == n_rounds
        else ("paused" if paused else ("signal_stopped" if signal_stopped else "wall_stopped"))
    )
    summary = {
        "status": status,
        "format_id": fmt,
        "preview_mode": preview_mode,
        "cursor": cursor,
        "model_sha256": parameter_hash(model),
        "parameters": sum(p.numel() for p in model.parameters()),
        "resume": str(resume_path),
        "games_per_hour": 3600.0 * rounds_this_session * cfg["games_per_round"] / max(session_seconds, 1e-6),
        "peak_gpu_mb": peak_gpu_mb,
        "session_seconds": round(session_seconds, 3),
        "wall_seconds": round(time.perf_counter() - started, 3),
        "config": cfg,
    }
    write_json(out / "summary.json", summary)
    return out / "summary.json"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--pause-after-rounds", type=int, default=None)
    ap.add_argument("--resume-from", type=Path, default=None)
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--games-per-round", type=int, default=None)
    ap.add_argument("--critic-warmup-rounds", type=int, default=None)
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--preview-mode", choices=("learned", "fixed_top3"), default=None)
    ap.add_argument("--preview-head", choices=("additive", "matchup"), default=None)
    ap.add_argument("--carryover-sample-prob", type=float, default=None)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    cfg = dict(DEFAULT_CONFIG)
    base_dir = ROOT
    if args.config is not None:
        cfg.update(json.loads(args.config.read_text(encoding="utf-8")))
        base_dir = args.config.resolve().parent
    if args.resume_from is None:
        if args.rounds is not None:
            cfg["ppo_rounds"] = int(args.rounds)
        if args.games_per_round is not None:
            cfg["games_per_round"] = int(args.games_per_round)
        if args.critic_warmup_rounds is not None:
            cfg["critic_warmup_rounds"] = int(args.critic_warmup_rounds)
        if args.width is not None:
            cfg["width"] = int(args.width)
        if args.preview_mode is not None:
            cfg["preview_mode"] = str(args.preview_mode)
        if args.preview_head is not None:
            cfg["preview_head"] = str(args.preview_head)
        if args.carryover_sample_prob is not None:
            cfg["carryover_sample_prob"] = float(args.carryover_sample_prob)
        if args.threads is not None:
            cfg["threads"] = int(args.threads)
        if args.device is not None:
            cfg["device"] = str(args.device)
        if args.seed is not None:
            cfg["seed"] = int(args.seed)

    print(train(args.out, cfg, base_dir=base_dir, pause_after_rounds=args.pause_after_rounds, resume_from=args.resume_from), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
