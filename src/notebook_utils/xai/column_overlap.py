import numpy as np


def column_overlap(s_edges, intervals: list[tuple[float, float]]) -> np.ndarray:
    """Part of the time of every column that lies inside the intervals.

    Example: a column of 0.1 s with 0.05 s inside an interval gives 0.5. The intervals must not
    overlap each other (e.g. the speech of the copies of a repeated recording).

    :param s_edges: Time edges of the map (columns + 1), in seconds.
    :param intervals: (start, end) pairs in seconds.
    :returns: One value from 0 to 1 per column.
    """
    edges = np.asarray(s_edges, dtype=float)
    lows, highs = edges[:-1], edges[1:]
    inside = np.zeros(lows.size)
    for start, end in intervals:
        inside += np.clip(np.minimum(highs, end) - np.maximum(lows, start), 0, None)
    return inside / (highs - lows)
