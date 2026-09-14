"""Persistent opponent league, payoff accounting, and promotion gates."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter
from collections.abc import Collection
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

LeagueMemberKind = Literal["bc", "ppo", "max_damage", "random"]
LeagueRole = Literal["parent", "historical", "exploiter", "guardrail"]
TeamMode = Literal["mirror", "pool"]


def metric_member_label(member_id: str, *, max_length: int = 24) -> str:
    """Return a stable, console-safe league label without truncation collisions."""
    if max_length < 10:
        raise ValueError("max_length must leave room for a digest")
    cleaned = "".join(
        char if char.isalnum() or char in "_-" else "_" for char in member_id
    )
    if len(cleaned) <= max_length:
        return cleaned
    digest = hashlib.blake2s(member_id.encode("utf-8"), digest_size=4).hexdigest()
    return f"{cleaned[: max_length - len(digest) - 1]}_{digest}"


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


@dataclass(frozen=True)
class LeagueMember:
    """One immutable policy in the opponent population."""

    member_id: str
    kind: LeagueMemberKind
    role: LeagueRole
    checkpoint: str | None = None
    team_mode: TeamMode = "pool"
    weight: float = 1.0

    def validate(self) -> None:
        if not self.member_id or any(c.isspace() for c in self.member_id):
            raise ValueError("League member_id must be non-empty and contain no spaces")
        if self.kind in {"bc", "ppo"} and not self.checkpoint:
            raise ValueError(f"{self.member_id}: {self.kind} member needs a checkpoint")
        if self.kind in {"max_damage", "random"} and self.checkpoint:
            raise ValueError(f"{self.member_id}: heuristic member cannot have a checkpoint")
        if self.weight <= 0 or not math.isfinite(self.weight):
            raise ValueError(f"{self.member_id}: weight must be finite and positive")


@dataclass(frozen=True)
class PromotionConfig:
    min_games_per_member: int = 20
    parent_win_rate: float = 0.55
    guardrail_win_rate: float = 0.50
    overall_win_rate: float = 0.50

    def validate(self) -> None:
        if self.min_games_per_member <= 0:
            raise ValueError("min_games_per_member must be positive")
        for name in ("parent_win_rate", "guardrail_win_rate", "overall_win_rate"):
            value = float(getattr(self, name))
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1")


@dataclass
class LeagueManifest:
    league_id: str
    members: list[LeagueMember]
    sampler: Literal["weighted", "pfsp"] = "pfsp"
    promotion: PromotionConfig = field(default_factory=PromotionConfig)
    version: int = 1

    def validate(self) -> None:
        if self.version != 1:
            raise ValueError(f"Unsupported league manifest version: {self.version}")
        if self.sampler not in {"weighted", "pfsp"}:
            raise ValueError(f"Unsupported league sampler: {self.sampler}")
        if not self.members:
            raise ValueError("League must contain at least one member")
        for member in self.members:
            member.validate()
        ids = [member.member_id for member in self.members]
        if len(ids) != len(set(ids)):
            raise ValueError("League member IDs must be unique")
        parents = [member for member in self.members if member.role == "parent"]
        if len(parents) != 1:
            raise ValueError("League must contain exactly one parent")
        self.promotion.validate()

    def member(self, member_id: str) -> LeagueMember:
        for member in self.members:
            if member.member_id == member_id:
                return member
        raise KeyError(f"Unknown league member: {member_id}")

    @classmethod
    def load(cls, path: Path | str) -> LeagueManifest:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        manifest = cls(
            league_id=str(data["league_id"]),
            members=[LeagueMember(**row) for row in data["members"]],
            sampler=data.get("sampler", "pfsp"),
            promotion=PromotionConfig(**data.get("promotion", {})),
            version=int(data.get("version", 1)),
        )
        manifest.validate()
        return manifest

    def save(self, path: Path | str) -> None:
        self.validate()
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": self.version,
            "league_id": self.league_id,
            "sampler": self.sampler,
            "promotion": asdict(self.promotion),
            "members": [asdict(member) for member in self.members],
        }
        _write_json_atomic(target, payload)


@dataclass
class MatchStats:
    wins: int = 0
    losses: int = 0
    draws: int = 0

    @property
    def games(self) -> int:
        return self.wins + self.losses + self.draws

    @property
    def score(self) -> float:
        return (self.wins + 0.5 * self.draws) / self.games if self.games else 0.5

    def record(self, outcome: Literal["win", "loss", "draw"]) -> None:
        if outcome == "win":
            self.wins += 1
        elif outcome == "loss":
            self.losses += 1
        elif outcome == "draw":
            self.draws += 1
        else:
            raise ValueError(f"Unknown match outcome: {outcome}")


def score_confidence_interval(
    stats: MatchStats,
    *,
    z: float = 1.959963984540054,
) -> tuple[float, float]:
    """Approximate 95% Wilson interval for a win/draw/loss score.

    A draw contributes half a point, so the interval treats the observed score
    as a fractional Bernoulli success.  It is deliberately descriptive only;
    promotion gates continue to use the exact accumulated score and minimum
    game count.
    """
    n = stats.games
    if n <= 0:
        return (0.0, 1.0)
    p = max(0.0, min(1.0, stats.score))
    z2 = z * z
    denominator = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denominator
    half = z * ((p * (1.0 - p) / n) + z2 / (4.0 * n * n)) ** 0.5 / denominator
    return (max(0.0, center - half), min(1.0, center + half))


class PayoffTable:
    """Candidate-versus-member results, persisted as a small JSON artifact."""

    def __init__(self, rows: dict[str, dict[str, MatchStats]] | None = None) -> None:
        self.rows = rows or {}

    def stats(self, candidate_id: str, member_id: str) -> MatchStats:
        return self.rows.setdefault(candidate_id, {}).setdefault(member_id, MatchStats())

    def record(
        self,
        candidate_id: str,
        member_id: str,
        outcome: Literal["win", "loss", "draw"],
    ) -> None:
        self.stats(candidate_id, member_id).record(outcome)

    @classmethod
    def load(cls, path: Path | str) -> PayoffTable:
        target = Path(path)
        if not target.is_file():
            return cls()
        data = json.loads(target.read_text(encoding="utf-8"))
        rows = {
            candidate: {
                opponent: MatchStats(**counts)
                for opponent, counts in opponents.items()
            }
            for candidate, opponents in data.get("results", {}).items()
        }
        return cls(rows)

    def save(self, path: Path | str) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "results": {
                candidate: {
                    opponent: asdict(stats)
                    for opponent, stats in sorted(opponents.items())
                }
                for candidate, opponents in sorted(self.rows.items())
            },
        }
        _write_json_atomic(target, payload)


class LeagueSampler:
    """Weighted or loss-prioritized fictitious self-play (PFSP) sampler."""

    def __init__(
        self,
        manifest: LeagueManifest,
        payoffs: PayoffTable,
        *,
        candidate_id: str,
        seed: int | None = None,
        allowed_policy_kinds: Collection[str] | None = None,
    ) -> None:
        manifest.validate()
        self.manifest = manifest
        self.payoffs = payoffs
        self.candidate_id = candidate_id
        self.rng = random.Random(seed)
        self._kind_counts: Counter[str] = Counter()
        if allowed_policy_kinds is None:
            self.members = tuple(manifest.members)
        else:
            allowed = {str(kind).strip() for kind in allowed_policy_kinds if str(kind).strip()}
            unknown = allowed.difference({"bc", "ppo", "max_damage", "random"})
            if unknown:
                raise ValueError(
                    "Unsupported policy kind filter: "
                    + ", ".join(sorted(unknown))
                )
            self.members = tuple(
                member for member in manifest.members if member.kind in allowed
            )
            if not self.members:
                raise ValueError("Policy kind filter selected no league members")
        self.allowed_policy_kinds = (
            None
            if allowed_policy_kinds is None
            else tuple(sorted({member.kind for member in self.members}))
        )

    def weights(self) -> list[float]:
        weights: list[float] = []
        for member in self.members:
            weight = member.weight
            if self.manifest.sampler == "pfsp":
                stats = self.payoffs.stats(self.candidate_id, member.member_id)
                # Preserve a 20% floor so easy guardrails never disappear while
                # prioritizing opponents the learner currently loses to.
                weight *= 0.2 + (1.0 - stats.score) ** 2
            weights.append(weight)
        return weights

    def sample(self) -> LeagueMember:
        return self.rng.choices(self.members, weights=self.weights(), k=1)[0]

    @property
    def kind_counts(self) -> dict[str, int]:
        """Number of policy-kind selections made by the balanced sampler."""

        return dict(sorted(self._kind_counts.items()))

    def sample_balanced_by_kind(self) -> LeagueMember:
        """Sample a member while balancing policy *kinds* across episodes.

        PFSP still controls the member choice inside the selected kind.  The
        outer least-exposed-kind step prevents a large population of one
        architecture (usually BC or random guardrails) from dominating a
        general-team run, while retaining loss-prioritization within each
        stratum.  This is deliberately opt-in so legacy fixed-team runs keep
        their historical sampler behavior.
        """

        by_kind: dict[str, list[LeagueMember]] = {}
        for member in self.members:
            by_kind.setdefault(member.kind, []).append(member)
        kinds = sorted(by_kind)
        if not kinds:
            raise ValueError("League has no policy kinds to sample")
        minimum = min(self._kind_counts[kind] for kind in kinds)
        kinds = [kind for kind in kinds if self._kind_counts[kind] == minimum]
        kind = self.rng.choice(kinds)
        members = by_kind[kind]
        all_weights = self.weights()
        weight_by_id = {
            member.member_id: weight
            for member, weight in zip(self.members, all_weights, strict=True)
        }
        selected = self.rng.choices(
            members,
            weights=[weight_by_id[member.member_id] for member in members],
            k=1,
        )[0]
        self._kind_counts[kind] += 1
        return selected


@dataclass(frozen=True)
class PromotionDecision:
    promoted: bool
    reasons: tuple[str, ...]
    overall_win_rate: float
    games: int


def evaluate_promotion(
    manifest: LeagueManifest,
    payoffs: PayoffTable,
    candidate_id: str,
) -> PromotionDecision:
    """Apply the manifest's parent, guardrail, and aggregate promotion gates."""

    manifest.validate()
    cfg = manifest.promotion
    reasons: list[str] = []
    total_score = 0.0
    total_games = 0

    for member in manifest.members:
        stats = payoffs.stats(candidate_id, member.member_id)
        total_score += stats.wins + 0.5 * stats.draws
        total_games += stats.games
        if stats.games < cfg.min_games_per_member:
            reasons.append(
                f"{member.member_id}: {stats.games}/{cfg.min_games_per_member} games"
            )
            continue
        if member.role == "parent" and stats.score < cfg.parent_win_rate:
            reasons.append(
                f"{member.member_id}: parent score {stats.score:.1%} < "
                f"{cfg.parent_win_rate:.1%}"
            )
        if member.role == "guardrail" and stats.score < cfg.guardrail_win_rate:
            reasons.append(
                f"{member.member_id}: guardrail score {stats.score:.1%} < "
                f"{cfg.guardrail_win_rate:.1%}"
            )

    overall = total_score / total_games if total_games else 0.0
    if overall < cfg.overall_win_rate:
        reasons.append(
            f"overall score {overall:.1%} < {cfg.overall_win_rate:.1%}"
        )
    return PromotionDecision(
        promoted=not reasons,
        reasons=tuple(reasons),
        overall_win_rate=overall,
        games=total_games,
    )
