import numpy as np
import pytest
from lowpass_helpers import DESIGNS, NYQUIST, SAMPLE_RATE, STEP_HZ, white_noise

from audio_modifier.config import LOWPASS_DESIGN
from audio_modifier.modifications.lowpass.check_lowpass_design import check_lowpass_design
from audio_modifier.modifications.lowpass.design_lowpass import design_lowpass
from audio_modifier.modifications.lowpass.limit_bandwidth import limit_bandwidth
from audio_modifier.modifications.lowpass.lowpass_response_db import lowpass_response_db
from xai_audio_deepfake_shortcuts_audit.features.measure_bandwidth import measure_bandwidth
from xai_audio_deepfake_shortcuts_audit.features.measure_silence import measure_silence

CUTOFFS = [7760.0, 7280.0, 3800.0, 1000.0]


def test_default_design_is_fir():
    assert LOWPASS_DESIGN == DESIGNS["fir"]


@pytest.mark.parametrize("lowpass_hz", CUTOFFS)
@pytest.mark.parametrize("name", sorted(DESIGNS))
def test_stopband(name, lowpass_hz):
    """From lowpass_hz up to Nyquist the complete zero-phase filter attenuates by at least
    stop_atten_db (dense grid, plus lowpass_hz itself and Nyquist)."""
    design = DESIGNS[name]
    filter_ = design_lowpass(design, lowpass_hz, SAMPLE_RATE)
    frequencies = np.concatenate([[lowpass_hz, NYQUIST], np.linspace(lowpass_hz, NYQUIST, 100003)])

    attenuation = lowpass_response_db(filter_, frequencies, SAMPLE_RATE)

    assert attenuation.min() >= design["stop_atten_db"] - 1e-9


@pytest.mark.parametrize("lowpass_hz", CUTOFFS)
def test_passband(lowpass_hz):
    """Below the cut-off, per design (values of the CHANGELOG 0.5.0):
    - Butterworth: 6.02 dB down at its -3 dB point (complete filter = two passes);
    - Chebyshev II: no attenuation at 0 Hz (a monotonic passband);
    - elliptic: ripple at most pass_ripple_db (0.1 dB) up to its passband edge;
    - FIR: ripple < 0.01 dB up to lowpass_hz - transition_hz."""
    butter = design_lowpass(DESIGNS["butterworth"], lowpass_hz, SAMPLE_RATE)
    at_edge = lowpass_response_db(butter, [butter["passband_edge_hz"]], SAMPLE_RATE)[0]
    assert abs(at_edge - 20 * np.log10(2)) < 1e-6

    cheby = design_lowpass(DESIGNS["chebyshev2"], lowpass_hz, SAMPLE_RATE)
    assert abs(lowpass_response_db(cheby, [0.0], SAMPLE_RATE)[0]) < 1e-9

    for name, limit in [("elliptic", 0.1 + 1e-6), ("fir", 0.01)]:
        filter_ = design_lowpass(DESIGNS[name], lowpass_hz, SAMPLE_RATE)
        passband = np.linspace(0, filter_["passband_edge_hz"], 20001)
        attenuation = lowpass_response_db(filter_, passband, SAMPLE_RATE)
        assert attenuation.max() - min(attenuation.min(), 0) <= limit, name


@pytest.mark.parametrize("name", sorted(DESIGNS))
def test_zero_phase(name):
    """An impulse in the middle stays in the middle; the length does not change."""
    impulse = np.zeros(4001, dtype=np.float32)
    impulse[2000] = 1.0

    filtered = limit_bandwidth(impulse, SAMPLE_RATE, 3800.0, DESIGNS[name])

    assert filtered.dtype == np.float32
    assert filtered.size == impulse.size
    assert int(np.argmax(np.abs(filtered))) == 2000
    # symmetric around the middle (zero phase)
    assert np.allclose(filtered[:2000], filtered[2001:][::-1], atol=1e-7)


@pytest.mark.parametrize("name", sorted(DESIGNS))
def test_zeros_stay_zeros(name):
    assert not np.any(
        limit_bandwidth(np.zeros(8000, dtype=np.float32), SAMPLE_RATE, 3800.0, DESIGNS[name])
    )


@pytest.mark.parametrize(
    ("lowpass_hz", "trailing"), [(7280.0, 0.35), (3800.0, 0.35), (1000.0, 0.36)]
)
@pytest.mark.parametrize("name", sorted(DESIGNS))
def test_silence_around_sound(name, lowpass_hz, trailing):
    """A noise burst between zeros keeps its leading silence (0.46 s); the trailing silence
    stays within one hop: unchanged at 7280 and 3800 Hz, one hop longer at 1000 Hz (0.35 ->
    0.36 s, every design): the burst fades out, and without its high frequencies its last
    frames fall below the -30 dB threshold one hop earlier."""
    rng = np.random.default_rng(0)
    burst = 0.3 * rng.standard_normal(SAMPLE_RATE) * np.hanning(SAMPLE_RATE)
    waveform = np.concatenate([np.zeros(6400), burst, np.zeros(4800)]).astype(np.float32)

    filtered = limit_bandwidth(waveform, SAMPLE_RATE, lowpass_hz, DESIGNS[name])

    before = measure_silence(waveform, SAMPLE_RATE, -30.0, 25.0, 10.0)
    after = measure_silence(filtered, SAMPLE_RATE, -30.0, 25.0, 10.0)
    assert before == {"leading_silence_s_-30dB": 0.46, "trailing_silence_s_-30dB": 0.35}
    for key in before:
        assert abs(after[key] - before[key]) <= 0.01 + 1e-12, key
    assert after == {"leading_silence_s_-30dB": 0.46, "trailing_silence_s_-30dB": trailing}


# measured bandwidth (Hz) of white noise after the filter; it can be up to 3 steps (120 Hz)
# ABOVE lowpass_hz although the filter attenuates >= stop_atten_db there: the Hann window of
# the Welch measurement spreads the energy just below the cut-off into the next steps (a
# brick wall at 4000 Hz measures -3.3, -14.2, -36.3, -45.5 and -51.9 dB 0 to 4 steps above it)
NOISE_BANDWIDTH = {
    "butterworth": {7760.0: 7760.0, 7280.0: 7200.0, 3800.0: 3600.0},
    "chebyshev2": {7760.0: 7840.0, 7280.0: 7320.0, 3800.0: 3760.0},
    "elliptic": {7760.0: 7880.0, 7280.0: 7360.0, 3800.0: 3800.0},
    "fir": {7760.0: 7800.0, 7280.0: 7320.0, 3800.0: 3840.0},
}


@pytest.mark.parametrize("lowpass_hz", [7760.0, 7280.0, 3800.0])
@pytest.mark.parametrize("name", sorted(DESIGNS))
def test_noise_bandwidth(name, lowpass_hz):
    filtered = limit_bandwidth(white_noise(), SAMPLE_RATE, lowpass_hz, DESIGNS[name])

    bandwidth = measure_bandwidth(filtered, SAMPLE_RATE, 50.0, 25.0, 10.0)["bandwidth_hz"]

    assert bandwidth <= lowpass_hz + 3 * STEP_HZ
    assert bandwidth == NOISE_BANDWIDTH[name][lowpass_hz]


def test_brick_wall_leakage():
    """The reason for the +3 steps: noise cut off ideally at 4000 Hz (FFT) is measured with
    levels above -50 dB up to 3 steps above 4000 Hz."""
    import scipy.signal

    noise = np.random.default_rng(3).standard_normal(20 * SAMPLE_RATE)
    spectrum = np.fft.rfft(noise)
    spectrum[np.fft.rfftfreq(noise.size, 1 / SAMPLE_RATE) > 4000] = 0
    brick_wall = np.fft.irfft(spectrum, noise.size)
    frequencies, power = scipy.signal.welch(brick_wall, fs=SAMPLE_RATE, nperseg=400, noverlap=240)
    levels = 10 * np.log10(power / power.max())
    first = int(np.searchsorted(frequencies, 4000))

    assert np.round(levels[first : first + 5], 1).tolist() == [-3.3, -14.2, -36.3, -45.5, -51.9]
    assert measure_bandwidth(brick_wall, SAMPLE_RATE, 50.0, 25.0, 10.0)["bandwidth_hz"] == 4120.0


@pytest.mark.parametrize("lowpass_hz", [0.0, -100.0, 8000.0, 9000.0, float("nan"), float("inf")])
def test_bad_lowpass_hz(lowpass_hz):
    with pytest.raises(ValueError, match="lowpass_hz must be"):
        limit_bandwidth(white_noise(0.1), SAMPLE_RATE, lowpass_hz)


@pytest.mark.parametrize(
    ("design", "message"),
    [
        ({"type": "fir_kaiser", "stop_atten_db": 80.0, "transition_hz": 200.0}, "passband edge"),
        ({"type": "bessel", "order": 4, "stop_atten_db": 60.0}, "type from"),
        ({"type": "butterworth", "stop_atten_db": 60.0}, "exactly the keys"),
        ({"type": "butterworth", "order": 4, "stop_atten_db": 60.0, "x": 1}, "exactly the keys"),
        ({"type": "butterworth", "order": 2.5, "stop_atten_db": 60.0}, "whole number"),
        ({"type": "butterworth", "order": 0, "stop_atten_db": 60.0}, "> 0"),
        ({"type": "elliptic", "order": 4, "pass_ripple_db": -1.0, "stop_atten_db": 60.0}, "> 0"),
        ({"type": "chebyshev2", "order": 4, "stop_atten_db": True}, "must be a number"),
        ("fir_kaiser", "must be a dict"),
    ],
)
def test_bad_design(design, message):
    """A design that cannot meet the definition (FIR passband edge 150 - 200 <= 0 Hz) or a wrong
    dictionary: error, nothing is changed silently."""
    with pytest.raises(ValueError, match=message):
        limit_bandwidth(white_noise(0.1), SAMPLE_RATE, 150.0, design)


def test_check_catches_weak_design():
    """check_lowpass_design refuses a filter that attenuates less than required."""
    filter_ = design_lowpass(DESIGNS["chebyshev2"], 3800.0, SAMPLE_RATE)

    with pytest.raises(ValueError, match="attenuates only 60.00 dB"):
        check_lowpass_design(filter_, 70.0, 3800.0, SAMPLE_RATE)
