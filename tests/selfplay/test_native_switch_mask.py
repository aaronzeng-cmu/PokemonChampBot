import numpy as np
import pytest

from scripts.selfplay_native_evaluate import required_switch_mask


def test_native_forced_switch_cannot_choose_double_pass():
    original = np.array([True, True, False, True])
    projected = required_switch_mask(original, 0, ['pass, switch 3', 'pass, switch 4'])
    np.testing.assert_array_equal(projected, [False, True, False, True])
    np.testing.assert_array_equal(original, [True, True, False, True])


def test_native_switch_preserves_double_pass_when_legal():
    mask = np.array([True, False])
    assert required_switch_mask(mask, 0, ['pass, pass']) is mask
    with pytest.raises(ValueError, match='no replacement action'):
        required_switch_mask(mask, 0, ['pass, switch 3'])
