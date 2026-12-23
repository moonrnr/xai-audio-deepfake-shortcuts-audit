def value_label(value: float) -> str:
    """Text of a value above a bar: 2 decimals, or 3 if 2 decimals would show 0.00.

    :param value: The value.
    :returns: e.g. "5.27", "-0.17", "0.005", "0.000" (a value that is 0 also with 3 decimals).
    """
    text = f"{value:.2f}"
    if text in ("0.00", "-0.00"):
        text = f"{value:.3f}"
    # a tiny value such as -1e-6 would read "-0.000"
    return text.removeprefix("-") if text in ("-0.000", "-0.00") else text
