from pathlib import Path

import numpy as np
import pandas as pd


def read_map_csv(path: str | Path) -> tuple[np.ndarray, list[float], list[float]]:
    """Read a map written by write_map_csv.

    :param path: Path of the CSV file.
    :returns: (values of shape (rows, columns) with NaN for empty fields, lower band edges in Hz,
        starts of the time steps in seconds).
    """
    table = pd.read_csv(path)
    values = table.drop(columns="hz").to_numpy(dtype=float)
    starts = [float(column) for column in table.columns[1:]]
    return values, table["hz"].tolist(), starts
