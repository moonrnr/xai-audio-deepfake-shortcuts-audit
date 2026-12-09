import math

from audio_modifier.config import TRIM_POSITIONS


def validate_trim_params(
    trim_position: str,
    trim_keep_s: float,
    trim_threshold_db: float,
    trim_frame_ms: float,
    trim_hop_ms: float,
    sample_rate: int,
) -> None:
    """Check the parameters of --trim.

    Frame and hop must be a whole number of samples at sample_rate: find_speech_bounds turns
    milliseconds into samples with int(librosa.time_to_samples(ms / 1000, sr)), which cuts off
    the decimals (25.1 ms -> 401 samples) and, through float rounding, even gives one sample
    less for some whole values (62.5625 ms -> 1000 instead of 1001). A value is accepted only
    if it is a whole number of samples and find_speech_bounds gets exactly that number.

    :param trim_position: "start", "end" or "both".
    :param trim_keep_s: Seconds of silence to keep on each trimmed side; >= 0.
    :param trim_threshold_db: Silence threshold in dB relative to the loudest frame; < 0.
    :param trim_frame_ms: Frame length in milliseconds; > 0, a whole number of samples.
    :param trim_hop_ms: Step between two frames in milliseconds; > 0, a whole number of samples.
    :param sample_rate: Sample rate in Hz.
    :raises ValueError: If a parameter is out of range.
    """
    import librosa  # imported only here: librosa takes time to load

    if trim_position not in TRIM_POSITIONS:
        raise ValueError(f"trim_position must be one of {TRIM_POSITIONS}, got {trim_position!r}")
    values = {
        "trim_keep_s": trim_keep_s,
        "trim_threshold_db": trim_threshold_db,
        "trim_frame_ms": trim_frame_ms,
        "trim_hop_ms": trim_hop_ms,
    }
    for name, value in values.items():
        if not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number, got {value}")
    if trim_keep_s < 0:
        raise ValueError(f"trim_keep_s (--keep) must be >= 0, got {trim_keep_s}")
    if trim_threshold_db >= 0:
        raise ValueError(f"trim_threshold_db must be < 0, got {trim_threshold_db}")

    for name in ["trim_frame_ms", "trim_hop_ms"]:
        samples = values[name] * sample_rate / 1000
        whole = round(samples)
        used = int(librosa.time_to_samples(values[name] / 1000, sr=sample_rate))
        if whole < 1 or abs(samples - whole) > 1e-6 or used != whole:
            raise ValueError(
                f"{name} must be a whole number of samples (>= 1) at {sample_rate} Hz, got "
                f"{values[name]} ms = {samples:g} samples (e.g. 25 ms = 400 samples)"
            )
