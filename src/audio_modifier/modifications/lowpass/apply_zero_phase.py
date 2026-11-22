import numpy as np
import scipy.signal

from audio_modifier.config import LOWPASS_PAD_S


def apply_zero_phase(filter_: dict, waveform: np.ndarray, sample_rate: int) -> np.ndarray:
    """Apply a low-pass without delay (zero-phase); outside the recording counts as digital
    silence, the same for every design.

    FIR (symmetric, odd length): direct convolution, centred (mode "same"), i.e. with zeros
    outside the recording; samples the filter does not reach stay exactly 0. IIR (second-order
    sections): LOWPASS_PAD_S seconds of zeros on each side, sosfilt forwards and then backwards
    with zero initial state, then the padding is cut off again.

    :param filter_: Filter from design_lowpass.
    :param waveform: 1-D array of samples.
    :param sample_rate: Sample rate in Hz.
    :returns: Filtered samples as float64, same length as waveform.
    """
    samples = np.asarray(waveform, dtype=np.float64)
    if filter_["kind"] == "fir":
        return scipy.signal.convolve(samples, filter_["coefficients"], mode="same", method="direct")

    pad = round(LOWPASS_PAD_S * sample_rate)
    padded = np.concatenate([np.zeros(pad), samples, np.zeros(pad)])
    forwards = scipy.signal.sosfilt(filter_["coefficients"], padded)
    both = scipy.signal.sosfilt(filter_["coefficients"], forwards[::-1])[::-1]
    return both[pad : pad + samples.size]
