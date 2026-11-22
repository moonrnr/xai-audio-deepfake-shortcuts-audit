import math

import numpy as np
import scipy.optimize
import scipy.signal


def design_elliptic(
    order: int,
    pass_ripple_db: float,
    stop_atten_db: float,
    lowpass_hz: float,
    sample_rate: int,
) -> dict:
    """Elliptic low-pass whose complete zero-phase filter (forwards and backwards) attenuates by
    at least stop_atten_db from lowpass_hz up, with at most pass_ripple_db ripple in the
    passband.

    For ellip, scipy's frequency is the passband edge; the stopband edge follows from order,
    ripple and attenuation. One pass gets pass_ripple_db / 2 and stop_atten_db / 2. In the
    analog prototype (passband edge 1 rad/s) the stopband edge is the first frequency above 1
    where the attenuation reaches stop_atten_db / 2 (found with brentq). The bilinear transform
    maps it: tan(pi * f_stop / fs) = ratio * tan(pi * f_pass / fs), so with f_stop = lowpass_hz
    the passband edge is f_pass = fs / pi * atan(tan(pi * lowpass_hz / fs) / ratio).

    :param order: Order of the filter (>= 1).
    :param pass_ripple_db: Passband ripple of the complete filter, in dB.
    :param stop_atten_db: Attenuation of the complete filter from lowpass_hz up, in dB.
    :param lowpass_hz: Cut-off in Hz (the stopband edge).
    :param sample_rate: Sample rate in Hz.
    :returns: Filter: kind "sos", coefficients (second-order sections) and passband_edge_hz.
    :raises ValueError: If the stopband edge of the prototype cannot be found.
    """
    ripple, attenuation = pass_ripple_db / 2, stop_atten_db / 2
    zeros, poles, gain = scipy.signal.ellipap(order, ripple, attenuation)

    def excess_db(omega):
        _, response = scipy.signal.freqs_zpk(zeros, poles, gain, np.atleast_1d(omega))
        return -20 * np.log10(np.abs(response)) - attenuation

    grid = np.geomspace(1.0, 1e4, 200001)[1:]
    reached = np.flatnonzero(excess_db(grid) >= 0)
    if reached.size == 0:
        raise ValueError("cannot find the stopband edge of the elliptic prototype")
    first = reached[0]
    low = grid[first - 1] if first > 0 else 1.0
    ratio = scipy.optimize.brentq(lambda omega: excess_db(omega)[0], low, grid[first])

    pass_hz = (
        sample_rate / math.pi * math.atan(math.tan(math.pi * lowpass_hz / sample_rate) / ratio)
    )
    sos = scipy.signal.ellip(order, ripple, attenuation, pass_hz, fs=sample_rate, output="sos")
    return {"kind": "sos", "coefficients": sos, "passband_edge_hz": pass_hz}
