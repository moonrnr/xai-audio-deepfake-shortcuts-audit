import numpy as np

from audio_modifier.config import LOWPASS_DESIGN
from audio_modifier.modifications.lowpass.apply_zero_phase import apply_zero_phase
from audio_modifier.modifications.lowpass.design_lowpass import design_lowpass


def limit_bandwidth(
    waveform: np.ndarray, sample_rate: int, lowpass_hz: float, design: dict | None = None
) -> np.ndarray:
    """Low-pass a recording (--lowpass): from lowpass_hz up to the Nyquist frequency the
    complete zero-phase filter attenuates by at least design["stop_atten_db"], so the
    bandwidth above lowpass_hz is removed; there is no delay and the length stays the same.

    :param waveform: 1-D float32 array of samples.
    :param sample_rate: Sample rate in Hz.
    :param lowpass_hz: Cut-off in Hz, 0 < lowpass_hz < sample_rate / 2.
    :param design: Design dictionary (see design_lowpass); None for LOWPASS_DESIGN from
        config.py, the design of DEFAULT_LOWPASS_DESIGN. The CLI and modify_file call
        limit_bandwidth_named with a name of LOWPASS_DESIGNS; notebooks may pass any dictionary.
    :returns: Filtered samples as float32, same length.
    :raises ValueError: If lowpass_hz or the design is not valid, or the design cannot meet the
        attenuation.
    """
    filter_ = design_lowpass(LOWPASS_DESIGN if design is None else design, lowpass_hz, sample_rate)
    return apply_zero_phase(filter_, waveform, sample_rate).astype(np.float32)
