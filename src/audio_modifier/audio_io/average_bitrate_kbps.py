from pathlib import Path


def average_bitrate_kbps(path: str | Path, frames: int, sample_rate: int) -> float:
    """Average bitrate of a (lossy) audio file: its size in bits divided by its duration.

    The size includes any tags (e.g. ID3), so this is an approximation of the audio bitrate.

    :param path: Path to the audio file.
    :param frames: Number of samples per channel (header).
    :param sample_rate: Sample rate in Hz.
    :returns: Average bitrate in kbps.
    :raises ValueError: If frames or sample_rate is not positive.
    """
    if frames <= 0 or sample_rate <= 0:
        raise ValueError(f"frames and sample_rate must be > 0, got {frames} and {sample_rate}")
    return Path(path).stat().st_size * 8 / (frames / sample_rate) / 1000
