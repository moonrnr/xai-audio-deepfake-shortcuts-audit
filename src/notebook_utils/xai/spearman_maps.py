import numpy as np
from scipy.stats import spearmanr


def spearman_maps(first: np.ndarray, second: np.ndarray) -> float:
    """Spearman correlation of two maps of the same shape: do they rank the cells the same?

    1 = same order of the cells, 0 = no relation, -1 = reversed order. Cells that are NaN in
    either map are left out.

    :param first: Map of shape (rows, columns).
    :param second: Map of the same shape.
    :returns: The correlation (NaN if fewer than 2 cells are left or a map is constant).
    """
    first, second = np.ravel(first), np.ravel(second)
    keep = ~np.isnan(first) & ~np.isnan(second)
    if keep.sum() < 2:
        return float("nan")
    return float(spearmanr(first[keep], second[keep]).statistic)
