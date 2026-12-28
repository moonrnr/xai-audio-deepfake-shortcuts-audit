import numpy as np

from notebook_utils.xai.abs_sum_to_shape import abs_sum_to_shape
from notebook_utils.xai.random_grid_map import random_grid_map
from notebook_utils.xai.spearman_maps import spearman_maps


def chance_band(
    values: np.ndarray, model_name: str, file_id: str, n_maps: int = 1000
) -> tuple[float, float]:
    """Which similarity can happen by chance: the middle 95 % of the Spearman correlations
    between a map and n_maps random maps.

    Compared as in similarity_table and grad_cam_similarity_table: absolute values, and a random
    map of the full grid is first added up to the shape of the map (abs_sum_to_shape), e.g. to
    only time (1 x 41). Random map k has the text f"{file_id}_{k}".

    :param values: The map that the random maps replace the other map for, e.g. Grad-CAM.
    :param model_name: Key of config.MODELS (grid of the random maps).
    :param file_id: File id of the recording.
    :param n_maps: Number of random maps.
    :returns: (lower end, upper end): the 2.5 and the 97.5 percentile.
    """
    first = np.abs(np.asarray(values, dtype=float))
    results = [
        spearman_maps(
            first,
            abs_sum_to_shape(random_grid_map(model_name, f"{file_id}_{k}")["values"], first.shape),
        )
        for k in range(n_maps)
    ]
    low, high = np.nanpercentile(results, [2.5, 97.5])
    return float(low), float(high)
