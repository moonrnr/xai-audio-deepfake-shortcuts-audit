import numpy as np

from main_study_explainer.grid.cell_slices import cell_slices


def map_to_grid(values: np.ndarray, grid: dict) -> np.ndarray:
    """Sum of an STFT-shaped map inside every cell of the grid.

    :param values: Array of shape (257, frames), e.g. the importance of every bin and frame.
    :param grid: Grid of make_grid for the same input length.
    :returns: Array of shape (rows, columns); its sum equals the sum of values.
    """
    rows = len(grid["bin_edges"]) - 1
    columns = len(grid["frame_edges"]) - 1
    result = np.zeros((rows, columns))
    for row in range(rows):
        for column in range(columns):
            result[row, column] = values[cell_slices(grid, row, column)].sum()
    return result
