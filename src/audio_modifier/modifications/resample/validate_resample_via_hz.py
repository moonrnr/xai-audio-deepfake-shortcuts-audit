import math


def validate_resample_via_hz(resample_via_hz: float, sample_rate: int) -> None:
    """Check the rate of --resample-via: a whole, finite number with 0 < HZ < sample_rate.

    :param resample_via_hz: Rate in Hz the recording passes through, e.g. 8000.
    :param sample_rate: Sample rate of the recording in Hz.
    :raises ValueError: If resample_via_hz is not a finite whole number or not between 0 and the
        sample rate.
    """
    if not math.isfinite(resample_via_hz) or not float(resample_via_hz).is_integer():
        raise ValueError(f"resample_via_hz must be a whole number, got {resample_via_hz}")
    if not 0 < resample_via_hz < sample_rate:
        raise ValueError(
            f"resample_via_hz must be > 0 and < {sample_rate} Hz (the sample rate), "
            f"got {resample_via_hz}"
        )
