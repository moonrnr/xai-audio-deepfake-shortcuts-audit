import numpy as np

from main_study_explainer.config import GRID_MIN_COVERAGE


def coarse_to_grid(values: np.ndarray, hz_edges, s_edges, grid: dict) -> np.ndarray:
    """Coarse map (e.g. Grad-CAM) on the common grid: every grid cell gets the mean of all
    coarse cells that overlap it, weighted by the length of the overlap in Hz and in seconds.

    No coarse value is dropped or counted too often, whether the coarse map is finer or coarser
    than the grid. A grid cell that the coarse cells cover by less than GRID_MIN_COVERAGE (share
    of its area) gets NaN (e.g. AASIST Grad-CAM in 7,500-8,000 Hz: its layer ends at 7,692 Hz),
    so later code must use np.nansum / np.nanmean.

    Example: coarse cells 0-0.139 s (value a) and 0.139-0.278 s (value b), grid cell 0.1-0.2 s
    -> (0.039 a + 0.061 b) / 0.1.

    :param values: Coarse map of shape (frequency cells, time cells); 1 on an axis without edges.
    :param hz_edges: Edges of the coarse frequency cells in Hz (low to high), or None if the
        map has only time (then the result has 1 row).
    :param s_edges: Edges of the coarse time cells in seconds, or None if the map has only
        frequency (then the result has 1 column).
    :param grid: Grid of make_grid.
    :returns: Array of shape (rows or 1, columns or 1).
    """
    weights, coverages = [], []
    for edges, grid_edges in ((hz_edges, grid["hz_edges"]), (s_edges, grid["s_edges"])):
        if edges is None:
            weights.append(np.ones((1, 1)))
            coverages.append(np.ones(1))
            continue
        edges = np.asarray(edges, dtype=float)
        grid_edges = np.asarray(grid_edges, dtype=float)
        # overlap (grid cells x coarse cells) in Hz or seconds
        low = np.maximum(grid_edges[:-1, None], edges[None, :-1])
        high = np.minimum(grid_edges[1:, None], edges[None, 1:])
        overlap = np.clip(high - low, 0.0, None)
        weights.append(overlap)
        coverages.append(overlap.sum(axis=1) / np.diff(grid_edges))
    (hz_weights, s_weights), (hz_coverage, s_coverage) = weights, coverages
    totals = np.outer(hz_weights.sum(axis=1), s_weights.sum(axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        result = hz_weights @ np.asarray(values, dtype=float) @ s_weights.T / totals
    result[np.outer(hz_coverage, s_coverage) < GRID_MIN_COVERAGE] = np.nan
    return result
