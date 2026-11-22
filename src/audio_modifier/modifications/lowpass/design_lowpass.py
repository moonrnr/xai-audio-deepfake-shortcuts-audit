import math
import numbers

from audio_modifier.config import LOWPASS_DESIGN_KEYS
from audio_modifier.modifications.lowpass.check_lowpass_design import check_lowpass_design
from audio_modifier.modifications.lowpass.design_butterworth import design_butterworth
from audio_modifier.modifications.lowpass.design_chebyshev2 import design_chebyshev2
from audio_modifier.modifications.lowpass.design_elliptic import design_elliptic
from audio_modifier.modifications.lowpass.design_fir_kaiser import design_fir_kaiser
from audio_modifier.modifications.lowpass.validate_lowpass_hz import validate_lowpass_hz


def design_lowpass(design: dict, lowpass_hz: float, sample_rate: int) -> dict:
    """Design a zero-phase low-pass from a design dictionary, with one meaning of lowpass_hz for
    every type: from lowpass_hz up to the Nyquist frequency the complete filter attenuates by at
    least design["stop_atten_db"]. A design that cannot meet this is an error.

    Design dictionaries ("type", "stop_atten_db" and the keys of LOWPASS_DESIGN_KEYS):
    {"type": "butterworth", "order": 8, "stop_atten_db": 60.0},
    {"type": "chebyshev2", "order": 8, "stop_atten_db": 60.0},
    {"type": "elliptic", "order": 6, "pass_ripple_db": 0.1, "stop_atten_db": 60.0},
    {"type": "fir_kaiser", "transition_hz": 200.0, "stop_atten_db": 80.0}.

    :param design: Design dictionary.
    :param lowpass_hz: Cut-off in Hz, 0 < lowpass_hz < sample_rate / 2.
    :param sample_rate: Sample rate in Hz.
    :returns: Filter: kind ("sos" or "fir"), coefficients and passband_edge_hz.
    :raises ValueError: If lowpass_hz or the design dictionary is not valid, or the design
        cannot meet the attenuation.
    """
    validate_lowpass_hz(lowpass_hz, sample_rate)
    if not isinstance(design, dict) or design.get("type") not in LOWPASS_DESIGN_KEYS:
        raise ValueError(
            f"design must be a dict with a type from {sorted(LOWPASS_DESIGN_KEYS)}, got {design!r}"
        )
    expected = {"type", "stop_atten_db", *LOWPASS_DESIGN_KEYS[design["type"]]}
    if set(design) != expected:
        raise ValueError(
            f"design of type {design['type']!r} needs exactly the keys {sorted(expected)}"
        )
    for key in expected - {"type"}:
        value = design[key]
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise ValueError(f"design {key} must be a number, got {value!r}")
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"design {key} must be a finite number > 0, got {value!r}")
    if "order" in design and int(design["order"]) != design["order"]:
        raise ValueError(f"design order must be a whole number, got {design['order']!r}")

    attenuation = float(design["stop_atten_db"])
    if design["type"] == "butterworth":
        filter_ = design_butterworth(int(design["order"]), attenuation, lowpass_hz, sample_rate)
    elif design["type"] == "chebyshev2":
        filter_ = design_chebyshev2(int(design["order"]), attenuation, lowpass_hz, sample_rate)
    elif design["type"] == "elliptic":
        filter_ = design_elliptic(
            int(design["order"]),
            float(design["pass_ripple_db"]),
            attenuation,
            lowpass_hz,
            sample_rate,
        )
    else:
        filter_ = design_fir_kaiser(
            float(design["transition_hz"]), attenuation, lowpass_hz, sample_rate
        )
    check_lowpass_design(filter_, attenuation, lowpass_hz, sample_rate)
    return filter_
