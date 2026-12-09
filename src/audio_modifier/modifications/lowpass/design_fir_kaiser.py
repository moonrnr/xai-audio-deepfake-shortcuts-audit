import numpy as np
import scipy.signal

from audio_modifier.modifications.lowpass.lowpass_response_db import lowpass_response_db


def design_fir_kaiser(
    transition_hz: float, stop_atten_db: float, lowpass_hz: float, sample_rate: int
) -> dict:
    """FIR low-pass with a Kaiser window, applied once and centred (symmetric, odd length:
    zero-phase), that attenuates by at least stop_atten_db from lowpass_hz up.

    The transition band is [lowpass_hz - transition_hz, lowpass_hz]: passband edge
    lowpass_hz - transition_hz, firwin cut-off (the middle) lowpass_hz - transition_hz / 2.
    kaiserord gives the length and beta; its formula is approximate, so the length grows by 2
    until the attenuation is reached (checked from lowpass_hz up to the Nyquist frequency).

    :param transition_hz: Width of the transition band in Hz.
    :param stop_atten_db: Attenuation from lowpass_hz up, in dB.
    :param lowpass_hz: Cut-off in Hz (the stopband edge).
    :param sample_rate: Sample rate in Hz.
    :returns: Filter: kind "fir", coefficients (taps) and passband_edge_hz.
    :raises ValueError: If the passband edge would be <= 0 Hz or the attenuation is not
        reached.
    """
    pass_hz = lowpass_hz - transition_hz
    if pass_hz <= 0:
        raise ValueError(
            f"FIR design: passband edge lowpass_hz - transition_hz = {pass_hz:g} Hz must be > 0 "
            f"(lowpass_hz {lowpass_hz:g} Hz, transition_hz {transition_hz:g} Hz)"
        )
    numtaps, beta = scipy.signal.kaiserord(stop_atten_db, transition_hz / (sample_rate / 2))
    numtaps |= 1
    frequencies = np.linspace(lowpass_hz, sample_rate / 2, 20001)
    for _ in range(100):
        taps = scipy.signal.firwin(
            numtaps, lowpass_hz - transition_hz / 2, window=("kaiser", beta), fs=sample_rate
        )
        filter_ = {"kind": "fir", "coefficients": taps, "passband_edge_hz": pass_hz}
        if lowpass_response_db(filter_, frequencies, sample_rate).min() >= stop_atten_db:
            return filter_
        numtaps += 2
    raise ValueError(f"FIR design does not reach {stop_atten_db:g} dB from {lowpass_hz:g} Hz")
