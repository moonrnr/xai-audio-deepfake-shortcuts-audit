import numpy as np

from audio_modifier.config import RESAMPLE_RES_TYPE
from audio_modifier.modifications.resample.validate_resample_via_hz import (
    validate_resample_via_hz,
)


def resample_via(waveform: np.ndarray, sample_rate: int, resample_via_hz: float) -> np.ndarray:
    """Resample a recording to resample_via_hz and back to its own rate (--resample-via), with
    librosa.resample (RESAMPLE_RES_TYPE, soxr) in both directions: the frequencies above
    resample_via_hz / 2 are removed, there is no delay and the length stays the same.

    librosa keeps sample 0 at time 0 and rounds each length up, so the round trip is never
    shorter than the input; the 0 to ceil(sample_rate / resample_via_hz) extra samples at the
    end are cut. Outside the recording counts as digital silence.

    :param waveform: 1-D float32 array of samples.
    :param sample_rate: Sample rate in Hz.
    :param resample_via_hz: Rate in Hz to pass through, a whole number, 0 < HZ < sample_rate.
    :returns: Resampled samples as float32, same length.
    :raises ValueError: If resample_via_hz is not valid.
    :raises RuntimeError: If the round trip is shorter than the input (it never should be).
    """
    validate_resample_via_hz(resample_via_hz, sample_rate)
    # imported only here: librosa takes time to load
    import librosa

    via = int(resample_via_hz)
    lowered = librosa.resample(
        waveform, orig_sr=sample_rate, target_sr=via, res_type=RESAMPLE_RES_TYPE
    )
    restored = librosa.resample(
        lowered, orig_sr=via, target_sr=sample_rate, res_type=RESAMPLE_RES_TYPE
    )
    if restored.size < waveform.size:
        raise RuntimeError(
            f"resampling via {via} Hz returned {restored.size} samples, fewer than the "
            f"{waveform.size} of the input"
        )
    return restored[: waveform.size].astype(np.float32)
