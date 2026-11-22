import math


def validate_lowpass_hz(lowpass_hz: float, sample_rate: int) -> None:
    """Check the cut-off of --lowpass: a finite number with 0 < lowpass_hz < sample_rate / 2.

    :param lowpass_hz: Cut-off in Hz.
    :param sample_rate: Sample rate in Hz.
    :raises ValueError: If lowpass_hz is not finite or not between 0 and the Nyquist frequency.
    """
    if not math.isfinite(lowpass_hz):
        raise ValueError(f"lowpass_hz must be a finite number, got {lowpass_hz}")
    if not 0 < lowpass_hz < sample_rate / 2:
        raise ValueError(
            f"lowpass_hz must be > 0 and < {sample_rate / 2:g} Hz (half the sample rate), "
            f"got {lowpass_hz}"
        )
