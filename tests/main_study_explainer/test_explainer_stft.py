import numpy as np
import pytest

from main_study_explainer.spectrogram.compute_stft import compute_stft
from main_study_explainer.spectrogram.invert_stft import invert_stft


@pytest.mark.parametrize("length", [64600, 16001])
def test_stft_and_back_gives_the_input(length):
    """64,600 samples (AASIST) and a length that is not a multiple of the hop (160)."""
    waveform = np.random.default_rng(0).uniform(-1, 1, length).astype(np.float32)
    stft = compute_stft(waveform)
    assert stft.shape == (257, 1 + length // 160)
    assert stft.dtype == np.complex128
    restored = invert_stft(stft, length)
    assert restored.shape == (length,)
    assert np.max(np.abs(restored - waveform)) < 1e-6
