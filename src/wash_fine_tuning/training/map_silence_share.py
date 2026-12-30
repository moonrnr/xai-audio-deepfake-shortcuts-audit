def map_silence_share(coarse, matrices: dict, silent):
    """Silence share of Grad-CAM maps (0 to 1): the coarse maps are put on the grid
    (grid_matrices, as coarse_to_grid), and the part of their absolute importance that lies on
    silence is taken (as silence_share of notebooks 19c and 19d, there in %). Empty grid cells
    count as 0.

    A map without any importance (all cells 0) gets the share 0 and is marked as empty: its
    denominator is replaced by 1 before the division, so there is no division by zero in the
    graph and its gradient stays finite (no 0 x infinity). The caller leaves it out of the mean
    (valid_mean).

    The same code works with numpy arrays and with torch tensors (then the share keeps the
    gradient of the maps); matrices and silent must be of the same kind as coarse.

    :param coarse: Coarse maps, (recordings, coarse rows, coarse columns) or one map (rows,
        columns).
    :param matrices: grid_matrices ("rows", "columns", "cells").
    :param silent: silent_columns of every recording, (recordings, grid columns) or (grid
        columns,) for one map.
    :returns: {"maps": the maps on the grid (empty cells 0), "shares": one share per recording,
        "empty": True for a map without importance (share 0)}.
    """
    maps = matrices["rows"] @ coarse @ matrices["columns"].T * matrices["cells"]
    importance = abs(maps)
    total = importance.sum(-1).sum(-1)
    on_silence = (importance.sum(-2) * silent).sum(-1)
    empty = total == 0
    # a safe denominator: 1 for an empty map (then on_silence is 0, so the share is 0)
    return {"maps": maps, "shares": on_silence / (total + empty), "empty": empty}
