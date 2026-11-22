import numpy as np

from audio_modifier.modifications.trim.find_trim_cuts import find_trim_cuts


def trim_silence(
    waveform: np.ndarray,
    sample_rate: int,
    trim_position: str,
    trim_keep_s: float,
    trim_threshold_db: float,
    trim_frame_ms: float,
    trim_hop_ms: float,
) -> np.ndarray:
    """Remove the silence at the start, the end or both (--trim), keeping trim_keep_s seconds
    of it on each trimmed side; samples are only removed, never changed (no fade, no padding,
    no resampling). The cut positions come from find_trim_cuts.

    :param waveform: 1-D float32 array of samples.
    :param sample_rate: Sample rate in Hz.
    :param trim_position: "start", "end" or "both".
    :param trim_keep_s: Seconds of silence to keep on each trimmed side.
    :param trim_threshold_db: Silence threshold in dB relative to the loudest frame.
    :param trim_frame_ms: Frame length in milliseconds.
    :param trim_hop_ms: Step between two frames in milliseconds.
    :returns: waveform[cut_start:cut_end] as a new float32 array.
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
    return waveform[cuts["cut_start"] : cuts["cut_end"]].copy()
