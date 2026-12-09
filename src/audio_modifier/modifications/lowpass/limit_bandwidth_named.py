import numpy as np

from audio_modifier.modifications.lowpass.limit_bandwidth import limit_bandwidth
from audio_modifier.modifications.lowpass.resolve_lowpass_design import resolve_lowpass_design


def limit_bandwidth_named(
    waveform: np.ndarray, sample_rate: int, lowpass_hz: float, lowpass_design: str
) -> np.ndarray:
    """Low-pass a recording with a named design (--lowpass with --lowpass-design): the
    modification that modify_file runs for "lowpass", with the parameters of the report.

    :param waveform: 1-D float32 array of samples.
    :param sample_rate: Sample rate in Hz.
    :param lowpass_hz: Cut-off in Hz, 0 < lowpass_hz < sample_rate / 2.
    :param lowpass_design: A name of LOWPASS_DESIGNS in config.py (normalize_params fills in
        DEFAULT_LOWPASS_DESIGN when it is not given).
    :returns: Filtered samples as float32, same length (limit_bandwidth).
    :raises ValueError: If the name is unknown, lowpass_hz is not valid, or the design cannot
        meet the attenuation.
    """
    design = resolve_lowpass_design(lowpass_design)
    return limit_bandwidth(waveform, sample_rate, lowpass_hz, design)
