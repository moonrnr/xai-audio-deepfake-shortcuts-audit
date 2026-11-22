import math
import numbers

from audio_modifier.config import FLOAT_PARAMETERS, MODIFICATION_PARAMETERS, PARAMETER_DEFAULTS


def normalize_params(modification: str, params: dict | None) -> dict:
    """Check and complete the parameters of a modification: refuse parameters that do not
    belong to it, fill in the defaults (PARAMETER_DEFAULTS), refuse missing required ones and
    convert those of FLOAT_PARAMETERS to float, so a run and its report row are the same for
    -6 and -6.0 and show the values actually used.

    :param modification: Name of the modification, e.g. "gain"; an unknown name is left to
        modify_file (the parameters are then only copied and converted).
    :param params: Keyword arguments of the modification; None for no arguments.
    :returns: A new dictionary, in the order of MODIFICATION_PARAMETERS.
    :raises ValueError: If a parameter does not belong to the modification, a required one
        is missing, or a parameter of FLOAT_PARAMETERS is not a real number (a bool is
        refused too) or is not finite.
    """
    params = {} if params is None else dict(params)
    if modification in MODIFICATION_PARAMETERS:
        allowed = MODIFICATION_PARAMETERS[modification]
        extra = sorted(set(params) - set(allowed))
        if extra:
            raise ValueError(
                f"parameters {extra} do not belong to modification {modification!r} "
                f"(allowed: {allowed})"
            )
        for name in allowed:
            if name not in params and name in PARAMETER_DEFAULTS:
                params[name] = PARAMETER_DEFAULTS[name]
        missing = [name for name in allowed if name not in params]
        if missing:
            raise ValueError(f"modification {modification!r} needs the parameters {missing}")
        params = {name: params[name] for name in allowed}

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
