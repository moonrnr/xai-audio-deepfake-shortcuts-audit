import scipy.signal


def design_chebyshev2(
    order: int, stop_atten_db: float, lowpass_hz: float, sample_rate: int
) -> dict:
    """Chebyshev type II low-pass whose complete zero-phase filter (forwards and backwards)
    attenuates by at least stop_atten_db from lowpass_hz up.

    For cheby2, scipy's frequency is the stopband edge: from there up one pass attenuates by at
    least its stopband attenuation (equiripple). One pass gets stop_atten_db / 2, so both passes
    together give stop_atten_db.

    :param order: Order of the filter (>= 1).
    :param stop_atten_db: Attenuation of the complete filter from lowpass_hz up, in dB.
    :param lowpass_hz: Cut-off in Hz (the stopband edge).
    :param sample_rate: Sample rate in Hz.
    :returns: Filter: kind "sos", coefficients (second-order sections) and passband_edge_hz
        (here the stopband edge, lowpass_hz: the passband of Chebyshev II has no fixed edge).
    """
    sos = scipy.signal.cheby2(order, stop_atten_db / 2, lowpass_hz, fs=sample_rate, output="sos")
    return {"kind": "sos", "coefficients": sos, "passband_edge_hz": float(lowpass_hz)}
