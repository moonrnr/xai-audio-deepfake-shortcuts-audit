import math

import scipy.signal


def design_butterworth(
    order: int, stop_atten_db: float, lowpass_hz: float, sample_rate: int
) -> dict:
    """Butterworth low-pass whose complete zero-phase filter (forwards and backwards)
    attenuates by stop_atten_db at lowpass_hz, and more above it.

    The filter runs twice, so its squared magnitude counts: 1 / (1 + (t / t_c) ** (2 * order))
    with t = tan(pi * f / sample_rate) (bilinear transform). Attenuation stop_atten_db at
    lowpass_hz gives t_c = t_L * (10 ** (stop_atten_db / 20) - 1) ** (-1 / (2 * order)); the -3 dB
    point of one pass is f_c = sample_rate / pi * atan(t_c). The response falls monotonically,
    so the attenuation is larger everywhere above lowpass_hz.

    :param order: Order of the filter (>= 1).
    :param stop_atten_db: Attenuation of the complete filter at lowpass_hz, in dB.
    :param lowpass_hz: Cut-off in Hz.
    :param sample_rate: Sample rate in Hz.
    :returns: Filter: kind "sos", coefficients (second-order sections) and passband_edge_hz
        (f_c, where one pass is 3 dB down, the complete filter 6 dB).
    """
    t_low = math.tan(math.pi * lowpass_hz / sample_rate)
    t_cut = t_low * (10 ** (stop_atten_db / 20) - 1) ** (-1 / (2 * order))
    cut_hz = sample_rate / math.pi * math.atan(t_cut)
    sos = scipy.signal.butter(order, cut_hz, fs=sample_rate, output="sos")
    return {"kind": "sos", "coefficients": sos, "passband_edge_hz": cut_hz}
