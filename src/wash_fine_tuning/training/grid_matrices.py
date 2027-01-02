import numpy as np

from main_study_explainer.config import GRID_MIN_COVERAGE


def grid_matrices(hz_edges, s_edges, grid: dict) -> dict:
    """coarse_to_grid of the explainer as two fixed matrices and a mask, so that the step of a
    Grad-CAM map to the grid can be part of the graph of the model:

        grid map = rows @ coarse map @ columns.T, cells with mask 0 are empty (NaN there).

    Every grid cell gets the mean of the coarse cells that overlap it, weighted by the length of
    the overlap in Hz and in seconds (the same weights as coarse_to_grid); a grid cell covered by
    less than GRID_MIN_COVERAGE of its area is empty (e.g. AASIST in 7,692-8,000 Hz). All inputs
    of mode original have the same edges, so the matrices are made once.

    :param hz_edges: Edges of the coarse rows in Hz (grad_cam_edges), low to high.
    :param s_edges: Edges of the coarse columns in seconds.
    :param grid: Grid of make_grid.
    :returns: {"rows": (grid rows, coarse rows), "columns": (grid columns, coarse columns),
        "cells": (grid rows, grid columns) with 1 for a cell with a value and 0 for an empty cell}.
    """
    matrices, coverages = [], []
    for edges, grid_edges in ((hz_edges, grid["hz_edges"]), (s_edges, grid["s_edges"])):
        edges = np.asarray(edges, dtype=float)
        grid_edges = np.asarray(grid_edges, dtype=float)
        low = np.maximum(grid_edges[:-1, None], edges[None, :-1])
        high = np.minimum(grid_edges[1:, None], edges[None, 1:])
        overlap = np.clip(high - low, 0.0, None)
        totals = overlap.sum(axis=1, keepdims=True)
        # a grid cell without any coarse cell gets weight 0 (and is empty, coverage 0)
        matrices.append(np.divide(overlap, totals, out=np.zeros_like(overlap), where=totals > 0))
        coverages.append(overlap.sum(axis=1) / np.diff(grid_edges))
    cells = (np.outer(*coverages) >= GRID_MIN_COVERAGE).astype(float)
    return {"rows": matrices[0], "columns": matrices[1], "cells": cells}
