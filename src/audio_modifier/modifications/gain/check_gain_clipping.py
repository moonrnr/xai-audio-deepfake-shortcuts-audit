import math

import numpy as np

from audio_modifier.modifications.gain.change_gain import change_gain


def check_gain_clipping(
    waveform: np.ndarray,
    sample_rate: int,
    value_range: tuple[float, float] | None,
    output_format: str,
    gain_db: float,
) -> list[str]:
    """Check before --gain is applied that the result stays inside the range of the output
    format; the program never clips. wav-float, mp3 and aac have no range (value_range None):
    any gain is accepted here, and check_waveform still refuses values that are not finite.

    The error names the input peak, the peak after the gain and the largest gain that does
    not clip, rounded down to 0.01 dB (so that this gain really works).

    :param waveform: 1-D float32 array of the input samples.
    :param sample_rate: Sample rate in Hz (passed to change_gain).
    :param value_range: Range of the output format, e.g. PCM_16_RANGE from config.py; None for
        float output (no check).
    :param output_format: Name of the output format, used in the error message.
    :param gain_db: Gain in dB.
    :returns: Warnings (always empty: a gain that fits needs no warning, and no range means
        nothing to check).
    :raises ValueError: If the gain would clip.
    """
    if value_range is None:
        return []
    low, high = value_range
    after = change_gain(waveform, sample_rate, gain_db)
    if after.min() >= low and after.max() <= high:
        return []

    # largest factor per sign (the integer ranges are not symmetric), in dB, rounded down
    limits = []
    if waveform.max() > 0:
        limits.append(high / float(waveform.max()))
    if waveform.min() < 0:
        limits.append(low / float(waveform.min()))
    largest_db = math.floor(20 * math.log10(min(limits)) * 100) / 100
    while True:
        fitted = change_gain(waveform, sample_rate, largest_db)
        if fitted.min() >= low and fitted.max() <= high:
            break
        largest_db = round(largest_db - 0.01, 2)

    raise ValueError(
        f"gain {gain_db:+} dB would clip ({output_format}): "
        f"input peak {float(np.max(np.abs(waveform))):.4g}, "
        f"after gain {float(np.max(np.abs(after))):.4g}; "
        f"largest gain without clipping: {largest_db:+.2f} dB; or use --output-format wav-float"
    )
