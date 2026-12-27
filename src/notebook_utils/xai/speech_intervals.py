def speech_intervals(
    bound_times: dict[str, list[float]], end_s: float
) -> list[tuple[float, float]]:
    """The speech of every copy of a recording in the model input as (start, end) pairs.

    A copy cut at the end of the input has a start but no end (speech_bound_times): its speech
    goes until the end of the input. In mode full there is only one copy.

    :param bound_times: speech_bound_times of the recording.
    :param end_s: End of the model input in seconds.
    :returns: List of (start, end) in seconds, one per copy.
    """
    missing = len(bound_times["start"]) - len(bound_times["end"])
    ends = bound_times["end"] + [end_s] * missing
    return list(zip(bound_times["start"], ends, strict=True))
