"""Computer vision bridge, with optional runtime components loaded on demand.

Importing a passive reader must not load OCR, policy models, or tap execution.
The package-level API remains available for existing callers.
"""

from importlib import import_module

_EXPORT_MODULES = {
    "ActionExecutor": "action_executor",
    "BattleFormat": "battle_format",
    "Tap": "action_executor",
    "TapSequence": "action_executor",
    "load_ui_coordinates": "action_executor",
    "EmulatorBridge": "emulator_bridge",
    "GameState": "perception",
    "PerceptionModule": "perception",
    "PerceptionResult": "perception",
    "LiveBattleTracker": "state_tracker",
}


def __getattr__(name: str):
    module = _EXPORT_MODULES.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f"{__name__}.{module}"), name)
    globals()[name] = value
    return value

__all__ = [
    "ActionExecutor",
    "BattleFormat",
    "EmulatorBridge",
    "GameState",
    "LiveBattleTracker",
    "PerceptionModule",
    "PerceptionResult",
    "Tap",
    "TapSequence",
    "load_ui_coordinates",
]
