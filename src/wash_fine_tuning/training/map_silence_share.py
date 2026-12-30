def map_silence_share(coarse, matrices: dict, silent):
    """Silence share of Grad-CAM maps (0 to 1): the coarse maps are put on the grid
    (grid_matrices, as coarse_to_grid), and the part of their absolute importance that lies on
    silence is taken (as silence_share of notebooks 19c and 19d, there in %). Empty grid cells
    count as 0.

    The same code works with numpy arrays and with torch tensors (then the share keeps the
    gradient of the maps); matrices and silent must be of the same kind as coarse.

    :param coarse: Coarse maps, (recordings, coarse rows, coarse columns) or one map (rows,
        columns).
    :param matrices: grid_matrices ("rows", "columns", "cells").
    :param silent: silent_columns of every recording, (recordings, grid columns) or (grid
        columns,) for one map.
    :returns: {"maps": the maps on the grid (empty cells 0), "shares": one share per recording
        (NaN for a map without importance)}.
    """
    maps = matrices["rows"] @ coarse @ matrices["columns"].T * matrices["cells"]
    importance = abs(maps)
    total = importance.sum(-1).sum(-1)
    on_silence = (importance.sum(-2) * silent).sum(-1)
    return {"maps": maps, "shares": on_silence / total}
