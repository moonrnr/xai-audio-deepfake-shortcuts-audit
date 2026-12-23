import numpy as np


def silence_columns(s_edges, bound_times: dict[str, list[float]]) -> np.ndarray:
    """Which time steps of a map are silence: the middle of the step is outside the speech
    bounds of every copy of the recording.

    Pauses inside the speech are not silence here (find_speech_bounds gives only the start and
    end). A copy cut at the end of the input has a start but no end: speech until the end.

    :param s_edges: Time edges of the map (columns + 1).
    :param bound_times: speech_bound_times.
    :returns: Bool array, one value per column (True = silence).
    """
    edges = np.asarray(s_edges, dtype=float)
    middles = (edges[:-1] + edges[1:]) / 2
    ends = bound_times["end"] + [np.inf] * (len(bound_times["start"]) - len(bound_times["end"]))
    speech = np.zeros(middles.size, dtype=bool)
    for start, end in zip(bound_times["start"], ends, strict=True):
        speech |= (middles >= start) & (middles <= end)
    return ~speech
