import numpy as np


def map_difference(new: np.ndarray, old: np.ndarray) -> dict:
    """How different two maps of the same recording are.

    :param new: Map of the new code (rows x columns, NaN = empty cell).
    :param old: Map of the old code, the same shape.
    :returns: {"difference_pct": largest |new - old| of a cell in % of the largest |old| cell
        (NaN if the shapes differ or the old map is empty), "same_empty": True if the empty cells
        are in the same places}.
    """
    new, old = np.asarray(new, dtype=float), np.asarray(old, dtype=float)
    if new.shape != old.shape:
        return {"difference_pct": float("nan"), "same_empty": False}
    same_empty = bool(np.array_equal(np.isnan(new), np.isnan(old)))
    largest = np.nanmax(np.abs(old)) if np.any(~np.isnan(old)) else 0.0
    if largest == 0:
        return {"difference_pct": float("nan"), "same_empty": same_empty}
    difference = np.nanmax(np.abs(new - old))
    return {"difference_pct": float(100 * difference / largest), "same_empty": same_empty}
