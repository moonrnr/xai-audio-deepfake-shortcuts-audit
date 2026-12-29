import math

import pandas as pd


def tolerance_row(
    check: str, model: str, largest: float, limit: float, unit: str = ""
) -> pd.DataFrame:
    """One check row of a largest difference: OK when it is at most the limit.

    :param check: Name of the check, e.g. "largest score difference".
    :param model: "aasist_l" or "aasist".
    :param largest: The largest difference; NaN when nothing could be compared (to look at).
    :param limit: Largest allowed value.
    :param unit: Unit written after the numbers, e.g. " %".
    :returns: One row with the columns check, model, expected, found, status.
    """
    ok = not math.isnan(largest) and largest <= limit
    return pd.DataFrame(
        {
            "check": [check],
            "model": [model],
            "expected": [f"at most {limit:g}{unit}"],
            "found": ["nothing to compare" if math.isnan(largest) else f"{largest:.3g}{unit}"],
            "status": ["OK" if ok else "to look at"],
        }
    )
