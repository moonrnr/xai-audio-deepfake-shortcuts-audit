import numpy as np


def check_waveform(
    waveform: np.ndarray, value_range: tuple[float, float] | None, output_format: str
) -> None:
    """Check a modified waveform before it is encoded: a non-empty 1-D float32 array, all values
    finite and, when value_range is given (the integer formats flac16, flac24, wav16), inside
    the range the format stores without clipping (ffmpeg would cut the values silently);
    wav-float, mp3 and aac have no range.

    :param waveform: Waveform returned by a modification.
    :param value_range: Lowest and highest value the output format stores, e.g. PCM_16_RANGE
        from config.py; None for no limit (float output).
    :param output_format: Name of the output format, used in the error message.
    :raises ValueError: If the waveform is not a non-empty 1-D float32 array, has a value
        that is not finite or has a value outside value_range.
    """
    if not isinstance(waveform, np.ndarray) or waveform.dtype != np.float32:
        raise ValueError(f"expected a float32 waveform, got {type(waveform).__name__}")
    if waveform.ndim != 1 or waveform.size == 0:
        raise ValueError(f"expected a non-empty 1-D waveform, got shape {waveform.shape}")

    not_finite = int(np.count_nonzero(~np.isfinite(waveform)))
    if not_finite:
        raise ValueError(f"waveform has {not_finite} value(s) that are not finite (NaN or inf)")

    if value_range is None:
        return
    low, high = value_range
    if waveform.min() < low or waveform.max() > high:
        peak = float(np.max(np.abs(waveform)))
        raise ValueError(
            f"samples outside the range of {output_format} [{low}, {high}] (largest absolute "
            f"value {peak}): {output_format} would cut them; use --output-format wav-float"
        )
