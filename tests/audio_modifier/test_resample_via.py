import numpy as np
import pytest
import scipy.signal
from lowpass_helpers import SAMPLE_RATE, STEP_HZ, white_noise

from audio_modifier.modifications.resample.resample_via import resample_via
from xai_audio_deepfake_shortcuts_audit.features.measure_bandwidth import measure_bandwidth
from xai_audio_deepfake_shortcuts_audit.features.measure_silence import measure_silence

RATES = [8000, 11025, 12000]

# measured bandwidth of white_noise(1.0) after the round trip (librosa 0.11.0, soxr 1.1.0,
# soxr_hq): 2 to 3 steps BELOW resample_via_hz / 2 (soxr cuts just below the new Nyquist)
NOISE_BANDWIDTH = {8000: 3920.0, 11025: 5400.0, 12000: 5880.0}


@pytest.mark.parametrize("resample_via_hz", RATES)
@pytest.mark.parametrize("length", [401, 15999, 16000, 16001, 16007])
def test_impulse_stays_in_the_middle(resample_via_hz, length):
    """No delay: an impulse in the middle stays there and the result is symmetric around it
    (up to float32 rounding); the length does not change (even, odd and prime lengths)."""
    waveform = np.zeros(length, dtype=np.float32)
    middle = length // 2
    waveform[middle] = 0.5
    resampled = resample_via(waveform, SAMPLE_RATE, resample_via_hz)

    assert resampled.dtype == np.float32
    assert resampled.size == length
    assert int(np.argmax(np.abs(resampled))) == middle
    side = min(middle, length - middle - 1, 300)
    left = resampled[middle - side : middle]
    right = resampled[middle + 1 : middle + 1 + side][::-1]
    assert np.abs(left - right).max() < 1e-6


@pytest.mark.parametrize("resample_via_hz", RATES)
@pytest.mark.parametrize("length", [3, 5, 11])
def test_very_short_input(resample_via_hz, length):
    """A few samples only: the length stays and the impulse peak stays in the middle, but the
    result is not exactly symmetric at 11025 and 12000 Hz (up to 0.06): soxr handles the edges
    of the recording on its own, and here the impulse is close to both. Measured: symmetric to
    1e-6 from about 400 samples (impulse more than 12.5 ms from each edge), see the test above."""
    waveform = np.zeros(length, dtype=np.float32)
    waveform[length // 2] = 0.5
    resampled = resample_via(waveform, SAMPLE_RATE, resample_via_hz)

    assert resampled.size == length
    assert int(np.argmax(np.abs(resampled))) == length // 2


@pytest.mark.parametrize("resample_via_hz", RATES)
def test_noise_bandwidth(resample_via_hz):
    """The measured bandwidth of white noise is at most resample_via_hz / 2, pinned per rate."""
    resampled = resample_via(white_noise(1.0), SAMPLE_RATE, resample_via_hz)
    bandwidth = measure_bandwidth(resampled, SAMPLE_RATE, 50.0, 25.0, 10.0)["bandwidth_hz"]

    assert bandwidth <= resample_via_hz / 2
    assert bandwidth == NOISE_BANDWIDTH[resample_via_hz]
    assert resample_via_hz / 2 - bandwidth <= 3 * STEP_HZ


@pytest.mark.parametrize("resample_via_hz", RATES)
def test_attenuation(resample_via_hz):
    """Long white noise: at least 55 dB down from resample_via_hz / 2 to 8000 Hz, and less than
    1 dB down 400 Hz below resample_via_hz / 2 (Welch with the stage 2 frames)."""
    noise = np.random.default_rng(1).standard_normal(SAMPLE_RATE * 30).astype(np.float32)
    resampled = resample_via(noise, SAMPLE_RATE, resample_via_hz)
    frequencies, before = scipy.signal.welch(noise, fs=SAMPLE_RATE, nperseg=400, noverlap=240)
    _, after = scipy.signal.welch(resampled, fs=SAMPLE_RATE, nperseg=400, noverlap=240)
    change_db = 10 * np.log10(after / before)

    assert change_db[frequencies >= resample_via_hz / 2].max() <= -55
    passband = np.argmin(np.abs(frequencies - (resample_via_hz / 2 - 400)))
    assert change_db[passband] >= -1


@pytest.mark.parametrize("resample_via_hz", RATES)
def test_silence(resample_via_hz):
    """All zeros stay exactly zero; the silence around a sound does not change."""
    zeros = np.zeros(SAMPLE_RATE, dtype=np.float32)
    assert not np.any(resample_via(zeros, SAMPLE_RATE, resample_via_hz))

    waveform = np.zeros(2 * SAMPLE_RATE, dtype=np.float32)
    burst = np.random.default_rng(2).standard_normal(8000) * np.hanning(8000)
    waveform[8000:16000] = (0.3 * burst).astype(np.float32)
    before = measure_silence(waveform, SAMPLE_RATE, -30.0, 25.0, 10.0)
    after = measure_silence(
        resample_via(waveform, SAMPLE_RATE, resample_via_hz), SAMPLE_RATE, -30.0, 25.0, 10.0
    )
    assert after == before


@pytest.mark.parametrize("resample_via_hz", [0, -8000, 16000, 20000, 8000.5, float("nan")])
def test_bad_rates(resample_via_hz):
    with pytest.raises(ValueError, match="resample_via_hz must be"):
        resample_via(white_noise(0.1), SAMPLE_RATE, resample_via_hz)


def test_low_rate_cut_at_the_end():
    """A very low rate adds many samples (up to ceil(16000 / HZ)); they are cut at the end, so
    the start stays aligned."""
    waveform = np.zeros(16001, dtype=np.float32)
    waveform[4000] = 0.5
    resampled = resample_via(waveform, SAMPLE_RATE, 7)
    assert resampled.size == waveform.size
