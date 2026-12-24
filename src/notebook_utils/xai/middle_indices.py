import numpy as np


def middle_indices(edges, grid_edges) -> np.ndarray:
    """Old grid rule (main_study_explainer 0.2.0), one axis: which raw cell contains the middle
    of every grid cell.

    :param edges: Edges of the raw cells (low to high), raw cells + 1 values.
    :param grid_edges: Edges of the grid cells, grid cells + 1 values.
    :returns: One index per grid cell; -1 if the middle is outside the raw cells.
    """
    edges = np.asarray(edges, dtype=float)
    grid_edges = np.asarray(grid_edges, dtype=float)
    middles = (grid_edges[:-1] + grid_edges[1:]) / 2
    index = np.searchsorted(edges, middles, side="right") - 1
    index[(middles < edges[0]) | (middles >= edges[-1])] = -1
    return index
