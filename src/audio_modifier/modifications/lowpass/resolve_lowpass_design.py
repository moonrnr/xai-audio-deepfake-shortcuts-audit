from audio_modifier.config import LOWPASS_DESIGNS


def resolve_lowpass_design(name: str) -> dict:
    """Look up a named low-pass design (--lowpass-design).

    :param name: A name of LOWPASS_DESIGNS in config.py, e.g. "fir_kaiser_200".
    :returns: The design dictionary of that name (see design_lowpass).
    :raises ValueError: If name is not a name of LOWPASS_DESIGNS.
    """
    if not isinstance(name, str) or name not in LOWPASS_DESIGNS:
        raise ValueError(f"unknown lowpass design {name!r}, choose from {list(LOWPASS_DESIGNS)}")
    return LOWPASS_DESIGNS[name]
