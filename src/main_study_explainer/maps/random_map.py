import numpy as np

from main_study_explainer.config import RANDOM_STATE


def random_map(grid: dict, file_id: str) -> np.ndarray:
    """Random map for comparison: values between 0 and 1 in the shape of the grid.

    The seed is RANDOM_STATE and the bytes of file_id (not hash(), which changes between runs),
    so every recording gets its own map and a repeated run gives the same one.

    :param grid: Grid of make_grid.
    :param file_id: File id of the recording, e.g. "LA_E_8983191".
    :returns: Array of shape (rows, columns) with values in [0, 1).
    """
    rows = len(grid["bin_edges"]) - 1
    columns = len(grid["frame_edges"]) - 1
    rng = np.random.default_rng([RANDOM_STATE, *file_id.encode()])
    return rng.random((rows, columns))
