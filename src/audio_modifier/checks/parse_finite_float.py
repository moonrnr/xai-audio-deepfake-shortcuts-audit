import argparse
import math


def parse_finite_float(text: str) -> float:
    """Read a command line value as a finite number (argparse type); nan and inf are refused.

    :param text: Value from the command line, e.g. "-6" or "2.5".
    :returns: The value as a float.
    :raises argparse.ArgumentTypeError: If the text is not a number or not finite (argparse
        then exits with code 2).
    """
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
    if not math.isfinite(value):
        raise argparse.ArgumentTypeError(f"must be a finite number, got {text!r}")
    return value
