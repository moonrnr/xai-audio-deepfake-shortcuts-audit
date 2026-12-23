import numpy as np
import pandas as pd


def strongest_cells(values: np.ndarray, n: int) -> pd.DataFrame:
    """The n cells of a map with the largest absolute value (the sign does not matter).

    :param values: Map (rows, columns); empty cells (NaN) are skipped.
    :param n: Number of cells (fewer if the map has fewer filled cells).
    :returns: Columns row, column, value; the strongest cell first.
    """
    flat = np.asarray(values, dtype=float).ravel()
    filled = np.flatnonzero(~np.isnan(flat))
    order = filled[np.argsort(-np.abs(flat[filled]), kind="stable")][:n]
    rows, columns = np.unravel_index(order, np.shape(values))
    return pd.DataFrame({"row": rows, "column": columns, "value": flat[order]})
