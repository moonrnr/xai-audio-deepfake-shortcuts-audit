import numpy as np


def cell_mask(grid: dict) -> np.ndarray:
    """Number of the grid cell of every bin and frame of the STFT, for captum FeatureAblation.

    Cell number = row * columns + column (row 0 = lowest band, column 0 = first time step). The
    edges are those of make_grid, so the Nyquist bin (256) belongs to the last band and the
    frames after the last full time step to the last column.

    :param grid: Grid of make_grid.
    :returns: Integer array of shape (257, frames) with values 0 ... rows * columns - 1.
    """
    bin_edges, frame_edges = grid["bin_edges"], grid["frame_edges"]
    rows = np.repeat(np.arange(len(bin_edges) - 1), np.diff(bin_edges))
    columns = np.repeat(np.arange(len(frame_edges) - 1), np.diff(frame_edges))
    return rows[:, None] * (len(frame_edges) - 1) + columns[None, :]
