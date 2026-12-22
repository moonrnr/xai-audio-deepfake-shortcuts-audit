from pathlib import Path

from main_study_runner.config import CODEC_EXTENSIONS, WAV_EXTENSION


def decoded_path(codec_path: str | Path) -> Path:
    """Path of the WAV float file decoded from a codec file: the same folder and name, .wav.

    :param codec_path: Path of an .mp3 or .m4a file written by audio-modifier.
    :returns: The path with .wav.
    :raises ValueError: If the path does not end with a codec extension.
    """
    codec_path = Path(codec_path)
    if codec_path.suffix not in CODEC_EXTENSIONS.values():
        raise ValueError(f"not a codec file: {codec_path}")
    return codec_path.with_suffix(WAV_EXTENSION)
