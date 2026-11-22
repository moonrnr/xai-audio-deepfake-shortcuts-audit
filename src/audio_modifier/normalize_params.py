import math
import numbers

from audio_modifier.config import FLOAT_PARAMETERS


def normalize_params(params: dict | None) -> dict:
    """Copy the parameters of a modification and convert those of FLOAT_PARAMETERS to float,
    so a run and its report row are the same for -6 and -6.0.

    :param params: Keyword arguments of the modification; None for no arguments.
    :returns: A new dictionary.
    :raises ValueError: If a parameter of FLOAT_PARAMETERS is not a real number (a bool is
        refused too) or is not finite.
    """
    params = {} if params is None else dict(params)
    for name in FLOAT_PARAMETERS:
        if name not in params:
            continue
        value = params[name]
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise ValueError(f"{name} must be a number, got {value!r}")
        if not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number, got {value!r}")
        params[name] = float(value)
    return params
