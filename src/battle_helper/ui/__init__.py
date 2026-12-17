"""Native companion UI for the battle helper.

Widgets live here. They consume :class:`HelperPresentation` and never hold an
engine or mutate a tracker. Import PySide6 only through :mod:`src.battle_helper.ui.app`.
"""

from .presentation import HelperPresentation, build_presentation

__all__ = ["HelperPresentation", "build_presentation"]
