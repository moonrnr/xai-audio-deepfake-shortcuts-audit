import numpy as np

from main_study_explainer.grid.cell_slices import cell_slices


def replace_cell(
    stft: np.ndarray, background_stft: np.ndarray, grid: dict, row: int, column: int
) -> np.ndarray:
    """Copy of an STFT in which one cell has the values of the same cell of the background.

    :param stft: Complex STFT of the model input (compute_stft); it is not changed.
    :param background_stft: Complex STFT of the background, same shape.
    :param grid: Grid of make_grid.
    :param row: Row of the cell.
    :param column: Column of the cell.
    :returns: New complex array of the same shape.
    """
    cell = cell_slices(grid, row, column)
    result = stft.copy()
    result[cell] = background_stft[cell]
    return result
