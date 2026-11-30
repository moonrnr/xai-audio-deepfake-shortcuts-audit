from audio_modifier.config import MP3_BITRATES_KBPS


def mp3_bitrate_not_below(kbps: float) -> int:
    """The smallest allowed MP3 bitrate at 16 kHz that is not below kbps, so writing an MP3
    input as MP3 again never lowers the bitrate (35.2 -> 40); above the highest rate, the
    highest one (160).

    :param kbps: Average bitrate of the input in kbps.
    :returns: A bitrate of MP3_BITRATES_KBPS in kbps.
    """
    for bitrate in MP3_BITRATES_KBPS:
        if bitrate >= kbps:
            return bitrate
    return MP3_BITRATES_KBPS[-1]
