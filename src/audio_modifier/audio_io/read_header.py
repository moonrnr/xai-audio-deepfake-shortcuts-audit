from pathlib import Path

import soundfile as sf

from audio_modifier.config import LOSSY_EXTENSIONS


def read_header(path: str | Path) -> dict[str, str | int]:
    """Read the header of an audio file with soundfile (the sound itself is not decoded).

    :param path: Path to the audio file.
    :returns: Dictionary with format, subtype, sample_rate_hz, channels and frames.
    :raises FileNotFoundError: If the file does not exist.
    :raises ValueError: If soundfile cannot read the header.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"input file not found: {path}")

    try:
        info = sf.info(path)
    except RuntimeError as error:
        if path.suffix.lower() in LOSSY_EXTENSIONS:
            raise ValueError(
                f"cannot read the header of {path}: {path.suffix} input is not supported yet, "
                "lossy input will be added with --codec"
            ) from error
        raise ValueError(f"cannot read the header of {path}: {error}") from error

    return {
        "format": info.format,
        "subtype": info.subtype,
        "sample_rate_hz": info.samplerate,
        "channels": info.channels,
        "frames": info.frames,
    }
