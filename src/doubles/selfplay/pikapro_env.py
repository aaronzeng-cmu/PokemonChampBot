"""Pikapro runtime access for the deployed NativeSlotPolicyV2 paths.

``pikapro`` (PyPI, pinned in requirements.txt) provides the Champions VGC ``VecEnv`` used for
training and the ``ChannelSession``/``action_table`` used to build observations and masks.
"""
from __future__ import annotations

from .common import require

FORMAT = 'championsvgc'
SUPPORTED_VERSIONS = ('0.2.', '0.3.')


def load_pikapro():
    try:
        import pikapro
    except ImportError as exc:
        raise ImportError('pikapro is not installed; run `pip install -r requirements.txt` '
                          '(pins pikapro==0.3.0).') from exc
    ver = str(getattr(pikapro, '__version__', '0.2.0'))
    require(ver.startswith(SUPPORTED_VERSIONS), f'Unexpected Pikapro version: {ver}')
    return pikapro
