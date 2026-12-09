import warnings

import numpy as np
import pytest

from audio_modifier.config import PCM_16_RANGE
from audio_modifier.modifications.gain.check_gain_clipping import check_gain_clipping


def test_no_range_no_error_no_warning():
    """value_range None (wav-float, since 0.9.0): any gain passes, no error, no warning."""
    waveform = np.array([0.0, 0.9, -1.2], dtype=np.float32)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert check_gain_clipping(waveform, 16000, None, "wav-float", 60.0) == []


def test_range_still_checked():
    """With a range (flac16) the same gain is an error."""
    waveform = np.array([0.0, 0.5, -0.5], dtype=np.float32)

    with pytest.raises(ValueError, match=r"gain \+60.0 dB would clip \(flac16\)"):
        check_gain_clipping(waveform, 16000, PCM_16_RANGE, "flac16", 60.0)
