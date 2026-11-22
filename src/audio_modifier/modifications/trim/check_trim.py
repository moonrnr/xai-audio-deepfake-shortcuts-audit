import numpy as np

from audio_modifier.modifications.trim.find_trim_cuts import find_trim_cuts


def check_trim(
    waveform: np.ndarray,
    sample_rate: int,
    value_range: tuple[float, float] | None,
    output_format: str,
    trim_position: str,
    trim_keep_s: float,
    trim_threshold_db: float,
    trim_frame_ms: float,
    trim_hop_ms: float,
) -> list[str]:
    """Check --trim before it is applied (MODIFICATION_CHECKS): the parameters are valid and
    the recording is not all silence; return a warning for each side that will not change.

    :param waveform: 1-D float32 array of the input samples.
    :param sample_rate: Sample rate in Hz.
    :param value_range: Range of the output format (not used: trimming does not change values).
    :param output_format: Name of the output format (not used).
    :param trim_position: "start", "end" or "both".
    :param trim_keep_s: Seconds of silence to keep on each trimmed side.
    :param trim_threshold_db: Silence threshold in dB relative to the loudest frame.
    :param trim_frame_ms: Frame length in milliseconds.
    :param trim_hop_ms: Step between two frames in milliseconds.
    :returns: Warnings, e.g. ["no-op: leading silence 0.05 s <= keep 0.07 s"]; empty if both
        requested sides are trimmed.
    :raises ValueError: If a parameter is out of range or the recording is all silence.
    """
    cuts = find_trim_cuts(
        waveform,
        sample_rate,
        trim_position,
        trim_keep_s,
        trim_threshold_db,
        trim_frame_ms,
        trim_hop_ms,
    )
    return cuts["warnings"]
