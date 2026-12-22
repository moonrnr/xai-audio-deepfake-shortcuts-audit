def cell_slices(grid: dict, row: int, column: int) -> tuple[slice, slice]:
    """Bins and frames of one cell of the grid, as slices of an STFT-shaped array.

    The same slices work for NumPy and torch arrays: stft[cell_slices(grid, row, column)].

    :param grid: Grid of make_grid.
    :param row: Row (frequency band, 0 = lowest).
    :param column: Column (time step, 0 = first).
    :returns: (slice of the bins, slice of the frames).
    """
    bins = slice(grid["bin_edges"][row], grid["bin_edges"][row + 1])
    frames = slice(grid["frame_edges"][column], grid["frame_edges"][column + 1])
    return bins, frames
