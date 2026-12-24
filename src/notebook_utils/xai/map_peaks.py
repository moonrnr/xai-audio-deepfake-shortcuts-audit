import numpy as np


def map_peaks(values: np.ndarray, hz_edges, s_edges) -> dict:
    """Largest plus value and largest minus value (the smallest value) of a map and their
    cells.

    :param values: Map of shape (rows, columns); NaN values are ignored.
    :param hz_edges: rows + 1 edges in Hz.
    :param s_edges: columns + 1 edges in seconds.
    :returns: max_plus, max_plus_s, max_plus_hz, max_minus, max_minus_s, max_minus_hz (place =
        start in s and lower edge in Hz of the cell; NaN on an axis with only one cell, e.g. the
        Hz of a Grad-CAM map with only time). If no value is below 0, max_minus is the smallest
        value anyway (then it is >= 0).
    """
    peaks = {}
    for name, index in (("max_plus", np.nanargmax(values)), ("max_minus", np.nanargmin(values))):
        row, column = np.unravel_index(index, values.shape)
        peaks[name] = float(values[row, column])
        peaks[f"{name}_s"] = float(s_edges[column]) if values.shape[1] > 1 else np.nan
        peaks[f"{name}_hz"] = float(hz_edges[row]) if values.shape[0] > 1 else np.nan
    return peaks
