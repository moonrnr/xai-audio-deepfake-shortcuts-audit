import numpy as np


def importance_shares(values: np.ndarray, axis: str) -> np.ndarray:
    """Share of the importance in every time step or frequency band of a map.

    Importance = absolute value of a cell (the sign does not matter). Share = sum of the
    importance in the step or band, in % of the sum of all absolute values of the map. Empty
    cells (NaN) count as 0.

    :param values: Map (rows = bands, columns = time steps); one row or column also works.
    :param axis: "time" (one share per column) or "frequency" (one share per row).
    :returns: 1-D array in %, sums to 100 (all zeros if the map has no importance).
    """
    importance = np.nan_to_num(np.abs(np.asarray(values, dtype=float)))
    sums = importance.sum(axis=0 if axis == "time" else 1)
    total = importance.sum()
    return 100 * sums / total if total > 0 else np.zeros_like(sums)
