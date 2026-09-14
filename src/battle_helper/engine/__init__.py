"""Calculation engine: a warm Showdown Champions worker behind a Python API."""

from .client import (
    ChampionsEngine,
    EngineError,
    EngineHealth,
    EngineTimeout,
    EngineUnavailable,
    EngineVersion,
)
from .context import (
    BundleContext,
    ContextBuilder,
    ContextEntity,
    EngineContextHandle,
    build_context_payload,
)

__all__ = [
    "BundleContext",
    "ChampionsEngine",
    "ContextBuilder",
    "ContextEntity",
    "EngineContextHandle",
    "EngineError",
    "EngineHealth",
    "EngineTimeout",
    "EngineUnavailable",
    "EngineVersion",
    "build_context_payload",
]
