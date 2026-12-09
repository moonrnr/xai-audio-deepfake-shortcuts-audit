import numpy as np

from audio_modifier.modifications.codec.validate_codec_params import validate_codec_params


def apply_codec(
    waveform: np.ndarray, sample_rate: int, codec: str, bitrate_kbps: float
) -> np.ndarray:
    """The modification of --codec: check the settings and keep the samples unchanged.

    The codec itself is applied when the output is written: modify_file writes the MP3 (.mp3)
    or AAC (.m4a) file exactly as the encoder produces it (encode_audio with the codec as the
    output format and the bitrate), without decoding it back. What the codec changes (also the
    end padding of MP3) is measured on the decoded output and recorded in the report.

    :param waveform: 1-D float32 array of samples.
    :param sample_rate: Sample rate in Hz.
    :param codec: "mp3" (libmp3lame) or "aac" (ffmpeg's native aac encoder).
    :param bitrate_kbps: Constant bitrate in kbps (validate_codec_params).
    :returns: The same samples.
    :raises ValueError: If the codec or the bitrate is not allowed.
    """
    validate_codec_params(codec, bitrate_kbps)
    return waveform
