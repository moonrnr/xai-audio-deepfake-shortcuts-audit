import numpy as np

from notebook_utils.xai.middle_indices import middle_indices


def coarse_to_grid_middle(values: np.ndarray, hz_edges, s_edges, grid: dict) -> np.ndarray:
    """Old grid rule of main_study_explainer 0.2.0 (only for notebook 14g): every grid cell gets
    the value of the raw cell that contains the middle of the grid cell.

    A raw result finer than the grid loses most of its values; a coarser one has some values
    counted twice. The explainer now uses the mean of all covered raw cells (coarse_to_grid).

    :param values: Raw map of shape (frequency cells, time cells); 1 on an axis without edges.
    :param hz_edges: Edges of the raw frequency cells in Hz, or None (only time).
    :param s_edges: Edges of the raw time cells in seconds, or None (only frequency).
    :param grid: Grid of make_grid.
    :returns: Array of shape (rows or 1, columns or 1); NaN where the middle is outside.
    """
    rows, columns = (
        np.zeros(1, dtype=int) if edges is None else middle_indices(edges, grid[name])
        for edges, name in ((hz_edges, "hz_edges"), (s_edges, "s_edges"))
    )
    result = np.full((len(rows), len(columns)), np.nan)
    for i, row in enumerate(rows):
        for j, column in enumerate(columns):
            if row >= 0 and column >= 0:
                result[i, j] = values[row, column]
    return result
