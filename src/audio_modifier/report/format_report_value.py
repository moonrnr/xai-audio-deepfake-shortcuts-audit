def format_report_value(value: object) -> str:
    """Turn one report value into text: a float with full precision (repr, e.g. 0.1, 1e-05,
    nan), everything else with str.

    :param value: A number or a text.
    :returns: The value as text.
    """
    if isinstance(value, float):
        return repr(value)
    return str(value)
