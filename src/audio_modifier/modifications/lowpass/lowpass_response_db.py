import numpy as np
import scipy.signal


def lowpass_response_db(filter_: dict, frequencies: np.ndarray, sample_rate: int) -> np.ndarray:
    """Attenuation of the COMPLETE zero-phase filter (as apply_zero_phase applies it) at the
    given frequencies: an IIR filter runs forwards and backwards, so its magnitude counts
    twice; a FIR filter is applied once, centred.

    :param filter_: Filter from design_lowpass (kind "sos" or "fir", coefficients).
    :param frequencies: Frequencies in Hz.
    :param sample_rate: Sample rate in Hz.
    :returns: Attenuation in dB (positive = quieter) at each frequency.
    """
    frequencies = np.asarray(frequencies, dtype=np.float64)
    if filter_["kind"] == "sos":
        _, response = scipy.signal.sosfreqz(filter_["coefficients"], frequencies, fs=sample_rate)
        magnitude = np.abs(response) ** 2
    else:
        _, response = scipy.signal.freqz(filter_["coefficients"], 1, frequencies, fs=sample_rate)
        magnitude = np.abs(response)
    return -20 * np.log10(np.maximum(magnitude, 1e-300))
