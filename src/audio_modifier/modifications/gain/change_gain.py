import math

import numpy as np


def change_gain(waveform: np.ndarray, sample_rate: int, gain_db: float) -> np.ndarray:
    """Change the loudness by gain_db decibels: multiply every sample by 10 ** (gain_db / 20),
    computed in float64 and returned as float32. Nothing else changes (no normalisation, no
    limiter, no dither); clipping is checked before by check_gain_clipping.

    :param waveform: 1-D float32 array of samples.
    :param sample_rate: Sample rate in Hz (not used).
    :param gain_db: Gain in dB, e.g. -6.0 (about half the amplitude) or 6.0.
    :returns: 1-D float32 array of the same length.
    :raises ValueError: If gain_db is not a finite number.
    """
    if not math.isfinite(gain_db):
        raise ValueError(f"gain_db must be a finite number, got {gain_db}")
    factor = 10 ** (gain_db / 20)
    return (waveform.astype(np.float64) * factor).astype(np.float32)
