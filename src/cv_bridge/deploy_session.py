"""Structured deployment logging for live ranked battle sessions."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.cv_bridge.control_faults import issue_taxonomy


@dataclass
class DeploySession:
    """One live deployment run with per-battle artifact folders."""

    session_dir: Path
    battle_format: str
    live: bool
    team_path: str | None
    max_battles: int | None
    battles_completed: int = 0
    _current_battle_dir: Path | None = None
    _session_issues: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def create(
        cls,
        root: Path,
        *,
        battle_format: str,
        live: bool,
        team_path: str | None,
        max_battles: int | None,
        metadata: dict[str, Any] | None = None,
    ) -> DeploySession:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        session_dir = root / f"session_{stamp}"
        session_dir.mkdir(parents=True, exist_ok=True)
        (session_dir / "battles").mkdir(exist_ok=True)
        sess = cls(
            session_dir=session_dir,
            battle_format=battle_format,
            live=live,
            team_path=team_path,
            max_battles=max_battles,
        )
        session_payload: dict[str, Any] = {
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "battle_format": battle_format,
            "live": live,
            "team_path": team_path,
            "max_battles": max_battles,
        }
        if metadata:
            session_payload.update(metadata)
        sess._write_json(
            session_dir / "session.json",
            session_payload,
        )
        return sess

    def should_continue_after_battle(self) -> bool:
        if self.max_battles is None:
            return True
        return self.battles_completed < self.max_battles

    def begin_battle(self) -> Path:
        index = self.battles_completed + 1
        battle_dir = self.session_dir / "battles" / f"battle_{index:03d}"
        battle_dir.mkdir(parents=True, exist_ok=True)
        (battle_dir / "screenshots").mkdir(exist_ok=True)
        self._current_battle_dir = battle_dir
        self._write_json(
            battle_dir / "battle_meta.json",
            {
                "battle_index": index,
                "started_utc": datetime.now(timezone.utc).isoformat(),
                "battle_format": self.battle_format,
            },
        )
        return battle_dir

    @property
    def current_battle_dir(self) -> Path | None:
        return self._current_battle_dir

    def record_issue(
        self,
        category: str,
        message: str,
        *,
        battle_dir: Path | None = None,
        **extra: Any,
    ) -> None:
        taxonomy = issue_taxonomy(category)
        for key, value in taxonomy.items():
            extra.setdefault(key, value)
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "category": category,
            "message": message,
            **extra,
        }
        self._session_issues.append(record)
        target = battle_dir or self._current_battle_dir
        if target is not None:
            issues_path = target / "issues.jsonl"
            with issues_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, default=str) + "\n")
        session_issues = self.session_dir / "session_issues.jsonl"
        with session_issues.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")

    def finalize_battle(
        self,
        *,
        meta: dict[str, Any] | None = None,
        issues: list[dict[str, Any]] | None = None,
    ) -> None:
        if self._current_battle_dir is None:
            return
        battle_dir = self._current_battle_dir
        payload = {
            "battle_index": self.battles_completed + 1,
            "ended_utc": datetime.now(timezone.utc).isoformat(),
        }
        if meta:
            payload.update(meta)
        meta_path = battle_dir / "battle_meta.json"
        existing: dict[str, Any] = {}
        if meta_path.is_file():
            existing = json.loads(meta_path.read_text(encoding="utf-8"))
        existing.update(payload)
        self._write_json(meta_path, existing)

        if issues:
            summary_path = battle_dir / "issues_summary.json"
            by_cat: dict[str, int] = {}
            for row in issues:
                cat = str(row.get("category") or "unknown")
                by_cat[cat] = by_cat.get(cat, 0) + 1
            self._write_json(
                summary_path,
                {"total": len(issues), "by_category": by_cat, "items": issues},
            )

        self.battles_completed += 1
        self._current_battle_dir = None
        self._write_session_summary()

    def _write_session_summary(self) -> None:
        by_cat: dict[str, int] = {}
        by_domain: dict[str, int] = {}
        by_disposition: dict[str, int] = {}
        for row in self._session_issues:
            cat = str(row.get("category") or "unknown")
            by_cat[cat] = by_cat.get(cat, 0) + 1
            domain = str(row.get("fault_domain") or "unclassified")
            disposition = str(row.get("fault_disposition") or "unclassified")
            by_domain[domain] = by_domain.get(domain, 0) + 1
            by_disposition[disposition] = by_disposition.get(disposition, 0) + 1
        self._write_json(
            self.session_dir / "session_summary.json",
            {
                "updated_utc": datetime.now(timezone.utc).isoformat(),
                "battles_completed": self.battles_completed,
                "issues_total": len(self._session_issues),
                "issues_by_category": by_cat,
                "issues_by_domain": by_domain,
                "issues_by_disposition": by_disposition,
            },
        )

    @staticmethod
    def _write_json(path: Path, payload: dict[str, Any]) -> None:
        path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
