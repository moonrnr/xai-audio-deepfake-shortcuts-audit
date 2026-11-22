import numpy as np

from audio_modifier.modifications.trim.validate_trim_params import validate_trim_params


def find_trim_cuts(
    waveform: np.ndarray,
    sample_rate: int,
    trim_position: str,
    trim_keep_s: float,
    trim_threshold_db: float,
    trim_frame_ms: float,
    trim_hop_ms: float,
) -> dict:
    """Find where to cut a recording for --trim, with the silence detection of stage 2
    (find_speech_bounds, the function measure_silence uses, with the same arguments).

    find_speech_bounds gives start (first sample of the first non-silent frame) and end (one
    past the last non-silent frame, at most the length), so the leading silence is start and
    the trailing silence is len - end samples. keep = round(trim_keep_s * sample_rate) samples
    of silence stay on each trimmed side: at the start the last keep samples before start, at
    the end the first keep samples after end. A side whose silence is <= keep is not changed
    and gives a warning; seconds in a warning are written exactly (repr).

    :param waveform: 1-D float32 array of samples.
    :param sample_rate: Sample rate in Hz.
    :param trim_position: "start", "end" or "both".
    :param trim_keep_s: Seconds of silence to keep on each trimmed side.
    :param trim_threshold_db: Silence threshold in dB relative to the loudest frame.
    :param trim_frame_ms: Frame length in milliseconds.
    :param trim_hop_ms: Step between two frames in milliseconds.
    :returns: Dictionary with cut_start and cut_end (the result is waveform[cut_start:cut_end])
        and warnings (list of texts, one per side that is not changed).
    :raises ValueError: If a parameter is out of range (validate_trim_params) or no sound is
        above the threshold (all silence).
    """
    # imported only here: librosa takes time to load
    from xai_audio_deepfake_shortcuts_audit.audio.find_speech_bounds import find_speech_bounds

    validate_trim_params(
        trim_position, trim_keep_s, trim_threshold_db, trim_frame_ms, trim_hop_ms, sample_rate
    )
    start, end = find_speech_bounds(
        waveform, sample_rate, trim_frame_ms, trim_hop_ms, trim_threshold_db
    )
    if start >= end:
        raise ValueError(
            f"no sound above the silence threshold of {trim_threshold_db:g} dB: the recording "
            "is all silence, nothing would be left"
        )

    keep = round(trim_keep_s * sample_rate)
    cut_start, cut_end = 0, int(waveform.size)
    warnings = []
    if trim_position in ("start", "both"):
        if start > keep:
            cut_start = start - keep
        else:
            warnings.append(
                f"no-op: leading silence {start / sample_rate!r} s <= keep {trim_keep_s!r} s"
            )
    if trim_position in ("end", "both"):
        trailing = int(waveform.size) - end
        if trailing > keep:
            cut_end = end + keep
        else:
            warnings.append(
                f"no-op: trailing silence {trailing / sample_rate!r} s <= keep {trim_keep_s!r} s"
            )
    return {"cut_start": cut_start, "cut_end": cut_end, "warnings": warnings}
