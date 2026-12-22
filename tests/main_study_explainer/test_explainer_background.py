import numpy as np
import pytest

from main_study_explainer.background.input_divisor import input_divisor
from main_study_explainer.background.loudest_frame_rms import loudest_frame_rms
from main_study_explainer.background.make_background import make_background
from main_study_scorer.audio.prepare_input import prepare_input
from main_study_scorer.audio.sonics_crop_or_pad import sonics_crop_or_pad
from xai_audio_deepfake_shortcuts_audit.audio.find_speech_bounds import find_speech_bounds
from xai_audio_deepfake_shortcuts_audit.features.config import THRESHOLD_DB


def recording(samples=40000, seed=3):
    return np.random.default_rng(seed).uniform(-0.5, 0.5, samples).astype(np.float32)


def rms(x):
    return np.sqrt(np.mean(np.square(x, dtype=np.float64)))


@pytest.mark.parametrize("model", ["aasist", "sonics_5s"])
def test_noise_rms_and_length(model):
    """RMS of the noise (times the divisor) = loudest frame - 40 dB; length of the model input."""
    waveform = recording()
    noise = make_background(waveform, "original", model, "noise")
    assert noise.shape == prepare_input(waveform, "original", model).shape
    expected = loudest_frame_rms(waveform) * 10 ** ((THRESHOLD_DB - 10) / 20)
    assert rms(noise) * input_divisor(waveform, model) == pytest.approx(expected, rel=1e-9)


def test_noise_same_seed_and_zeros():
    waveform = recording()
    first = make_background(waveform, "original", "aasist", "noise")
    assert np.array_equal(first, make_background(waveform, "original", "aasist", "noise"))
    # the short recording (40,000 samples) is repeated in the input of 64,600, the noise is not
    model_input = prepare_input(waveform, "original", "aasist")
    assert np.array_equal(model_input[:24600], model_input[40000:])
    assert not np.array_equal(first[:24600], first[40000:])
    assert not (make_background(waveform, "original", "aasist", "zeros")).any()
    with pytest.raises(ValueError):
        make_background(np.zeros(1000, dtype=np.float32), "original", "aasist", "zeros")


def test_input_divisor_is_the_one_of_prepare_input():
    """SONICS: the recording is divided by this number; speech models: 1.0."""
    waveform = recording(100000)
    divisor = input_divisor(waveform, "sonics_5s")
    window = sonics_crop_or_pad(waveform, 80000)
    np.testing.assert_allclose(
        prepare_input(waveform, "original", "sonics_5s") * divisor, window, rtol=1e-6, atol=1e-9
    )
    assert input_divisor(waveform, "aasist") == 1.0


@pytest.mark.parametrize("db_above, kept", [(1.0, True), (-1.0, False)])
def test_loudest_frame_rms_agrees_with_trim(db_above, kept):
    """A quiet part 1 dB above the threshold is kept by trim, 1 dB below it is cut."""
    loud = 0.5 * np.sin(2 * np.pi * 440 * np.arange(16000) / 16000)
    level = rms(loud) * 10 ** ((THRESHOLD_DB + db_above) / 20)
    quiet = np.sqrt(2) * level * np.sin(2 * np.pi * 440 * np.arange(8000) / 16000)
    waveform = np.concatenate([loud, quiet]).astype(np.float32)
    assert loudest_frame_rms(waveform) == pytest.approx(rms(loud), rel=1e-2)
    _, end = find_speech_bounds(waveform, threshold_db=THRESHOLD_DB)
    assert (end > 16000 + 4000) is kept
