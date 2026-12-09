import math

from audio_modifier.config import AAC_BITRATE_RANGE_KBPS, CODECS, MP3_BITRATES_KBPS


def validate_codec_params(codec: str, bitrate_kbps: float) -> None:
    """Check the settings of --codec: a known codec and a bitrate it allows at 16 kHz mono.

    MP3: one of MP3_BITRATES_KBPS (the MPEG-2 rates). AAC: a whole number of kbps within
    AAC_BITRATE_RANGE_KBPS (8 to 96).

    :param codec: "mp3" or "aac".
    :param bitrate_kbps: Constant bitrate in kbps.
    :raises ValueError: If the codec is unknown or the bitrate is not allowed for it.
    """
    if codec not in CODECS:
        raise ValueError(f"unknown codec {codec!r}, choose from {CODECS}")
    if not math.isfinite(bitrate_kbps) or not float(bitrate_kbps).is_integer():
        raise ValueError(f"bitrate_kbps must be a whole number, got {bitrate_kbps}")
    if codec == "mp3" and int(bitrate_kbps) not in MP3_BITRATES_KBPS:
        raise ValueError(
            f"MP3 at 16 kHz allows only the bitrates {MP3_BITRATES_KBPS} kbps, got {bitrate_kbps}"
        )
    low, high = AAC_BITRATE_RANGE_KBPS
    if codec == "aac" and not low <= bitrate_kbps <= high:
        raise ValueError(f"AAC at 16 kHz mono allows {low} to {high} kbps, got {bitrate_kbps}")
