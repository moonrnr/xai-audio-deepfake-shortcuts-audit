from pathlib import Path

from audio_modifier.audio_io.decode_audio import decode_audio
from audio_modifier.audio_io.encode_audio import encode_audio
from audio_modifier.config import SAMPLE_RATE_HZ


def decode_codec_file(codec_path: str | Path, wav_path: str | Path) -> int:
    """Decode an .mp3 / .m4a file of a codec run with ffmpeg and write it as WAV float.

    WAV float stores the decoded samples exactly, so this step adds nothing to the effect of the
    codec. encode_audio writes a temporary file and renames it only after ffmpeg succeeded, and
    replaces an existing wav_path.

    :param codec_path: Path of the codec file (16 kHz mono, written by audio-modifier).
    :param wav_path: Path of the WAV float file.
    :returns: Number of samples written.
    :raises FileNotFoundError: If the codec file or ffmpeg cannot be found.
    :raises RuntimeError: If ffmpeg fails or prints an error.
    """
    waveform = decode_audio(codec_path)
    encode_audio(waveform, SAMPLE_RATE_HZ, wav_path, "wav-float")
    return int(waveform.size)
