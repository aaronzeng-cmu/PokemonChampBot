"""Typed operational fault contract for the live CV/control pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class FaultDomain(str, Enum):
    PERCEPTION = "perception"
    STATE = "state"
    MASK = "mask"
    POLICY = "policy"
    SEARCH = "search"
    CONTROL = "control"
    CONTRACT = "contract"
    SESSION = "session"


class FaultSeverity(str, Enum):
    WARNING = "warning"
    RECOVERABLE = "recoverable"
    FATAL = "fatal"


class FaultDisposition(str, Enum):
    CONTINUE = "continue"
    LEGAL_FALLBACK = "legal_fallback"
    SKIP_DECISION = "skip_decision"
    DISABLE_FEATURE = "disable_feature"
    STOP_SESSION = "stop_session"


@dataclass
class ControlFault(RuntimeError):
    code: str
    message: str
    domain: FaultDomain
    severity: FaultSeverity
    disposition: FaultDisposition
    context: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        RuntimeError.__init__(self, self.message)

    def as_record(self) -> dict[str, Any]:
        return {
            "fault_code": self.code,
            "fault_domain": self.domain.value,
            "fault_severity": self.severity.value,
            "fault_disposition": self.disposition.value,
            "fault_context": dict(self.context),
        }


class MaskConstructionError(ControlFault):
    def __init__(self, code: str, message: str, **context: Any) -> None:
        super().__init__(
            code=str(code),
            message=str(message),
            domain=FaultDomain.MASK,
            severity=FaultSeverity.FATAL,
            disposition=FaultDisposition.SKIP_DECISION,
            context=context,
        )


def issue_taxonomy(category: str) -> dict[str, str]:
    """Classify legacy issue categories while their public names stay stable."""
    category = str(category or "unknown")
    if category.startswith("policy_"):
        domain, disposition = FaultDomain.POLICY, FaultDisposition.SKIP_DECISION
    elif "lookahead" in category or "search" in category:
        domain, disposition = FaultDomain.SEARCH, FaultDisposition.DISABLE_FEATURE
    elif category in {"unresolved_log", "unparsed_log", "unresolved_popup"} or category.endswith("_log"):
        domain, disposition = FaultDomain.PERCEPTION, FaultDisposition.CONTINUE
    elif "contract" in category:
        domain, disposition = FaultDomain.CONTRACT, FaultDisposition.STOP_SESSION
    elif category == "session_interrupted":
        domain, disposition = FaultDomain.SESSION, FaultDisposition.STOP_SESSION
    else:
        domain, disposition = FaultDomain.CONTROL, FaultDisposition.CONTINUE
    severity = (
        FaultSeverity.FATAL
        if disposition in {FaultDisposition.SKIP_DECISION, FaultDisposition.STOP_SESSION}
        else FaultSeverity.RECOVERABLE
    )
    return {
        "fault_domain": domain.value,
        "fault_severity": severity.value,
        "fault_disposition": disposition.value,
    }
