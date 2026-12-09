import numpy as np
import scipy.signal

from audio_modifier.config import LOWPASS_PAD_S
from audio_modifier.modifications.lowpass.lowpass_response_db import lowpass_response_db


def check_lowpass_design(
    filter_: dict, stop_atten_db: float, lowpass_hz: float, sample_rate: int
) -> None:
    """Check a designed low-pass: the complete zero-phase filter attenuates by at least
    stop_atten_db everywhere from lowpass_hz up to the Nyquist frequency (20 001 frequencies),
    the passband edge is above 0 Hz, and an IIR filter dies out within the zero padding of
    apply_zero_phase (LOWPASS_PAD_S).

    :param filter_: Filter from a design_* function.
    :param stop_atten_db: Required attenuation in dB.
    :param lowpass_hz: Cut-off in Hz.
    :param sample_rate: Sample rate in Hz.
    :raises ValueError: If the design does not meet one of these points.
    """
    if not filter_["passband_edge_hz"] > 0:
        raise ValueError(f"the passband edge {filter_['passband_edge_hz']:g} Hz must be > 0")

    frequencies = np.linspace(lowpass_hz, sample_rate / 2, 20001)
    attenuation = lowpass_response_db(filter_, frequencies, sample_rate)
    weakest = int(np.argmin(attenuation))
    if attenuation[weakest] < stop_atten_db - 1e-9:
        raise ValueError(
            f"the low-pass design attenuates only {attenuation[weakest]:.2f} dB at "
            f"{frequencies[weakest]:.1f} Hz; it must attenuate at least {stop_atten_db:g} dB "
            f"from {lowpass_hz:g} Hz up"
        )

    if filter_["kind"] == "sos":
        impulse = np.zeros(round(LOWPASS_PAD_S * sample_rate))
        impulse[0] = 1.0
        response = np.abs(scipy.signal.sosfilt(filter_["coefficients"], impulse))
        if response[-100:].max() > 1e-12 * response.max():
            raise ValueError(
                f"the IIR low-pass rings longer than the zero padding of {LOWPASS_PAD_S:g} s"
            )
