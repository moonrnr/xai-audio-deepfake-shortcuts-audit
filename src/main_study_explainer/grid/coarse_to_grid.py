import numpy as np


def coarse_to_grid(values: np.ndarray, hz_edges, s_edges, grid: dict) -> np.ndarray:
    """Coarse map (e.g. Grad-CAM) on the common grid: every grid cell gets the value of the
    coarse cell that contains the middle of the grid cell.

    A grid cell whose middle is outside the coarse edges gets NaN (e.g. AASIST Grad-CAM above
    7,692 Hz, which its layer does not see), so later code must use np.nansum / np.nanmean.

    :param values: Coarse map of shape (frequency cells, time cells); 1 on an axis without edges.
    :param hz_edges: Edges of the coarse frequency cells in Hz (low to high), or None if the
        map has only time (then the result has 1 row).
    :param s_edges: Edges of the coarse time cells in seconds, or None if the map has only
        frequency (then the result has 1 column).
    :param grid: Grid of make_grid.
    :returns: Array of shape (rows or 1, columns or 1).
    """
    indices = []
    for edges, grid_edges in ((hz_edges, grid["hz_edges"]), (s_edges, grid["s_edges"])):
        if edges is None:
            indices.append(np.zeros(1, dtype=int))
            continue
        edges = np.asarray(edges, dtype=float)
        grid_edges = np.asarray(grid_edges, dtype=float)
        middles = (grid_edges[:-1] + grid_edges[1:]) / 2
        index = np.searchsorted(edges, middles, side="right") - 1
        index[(middles < edges[0]) | (middles >= edges[-1])] = -1
        indices.append(index)
    rows, columns = indices
    result = np.full((len(rows), len(columns)), np.nan)
    for i, row in enumerate(rows):
        for j, column in enumerate(columns):
            if row >= 0 and column >= 0:
                result[i, j] = values[row, column]
    return result
