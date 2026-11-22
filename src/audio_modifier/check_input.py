def check_input(header: dict[str, str | int], sample_rate_hz: int, channels: int) -> None:
    """Check that an input file has the expected sample rate and number of channels; the
    program never resamples or mixes channels.

    :param header: Header from read_header.
    :param sample_rate_hz: Expected sample rate in Hz, e.g. SAMPLE_RATE_HZ from config.py.
    :param channels: Expected number of channels, e.g. CHANNELS from config.py.
    :raises ValueError: If the sample rate or the number of channels is different.
    """
    if header["channels"] != channels:
        raise ValueError(
            f"input must have {channels} channel(s), got {header['channels']} "
            "(the program never mixes channels)"
        )
    if header["sample_rate_hz"] != sample_rate_hz:
        raise ValueError(
            f"input must be {sample_rate_hz} Hz, got {header['sample_rate_hz']} Hz "
            "(the program never resamples)"
        )
