from pathlib import Path

import numpy as np
import pandas as pd


def write_map_csv(path: str | Path, values: np.ndarray, hz_edges, s_edges) -> None:
    """Write one map on the common grid as a small CSV file.

    Rows = frequency bands from low to high, first column "hz" = lower edge of the band in Hz;
    the other columns are the time steps, named by their start in seconds. A NaN (a cell that no
    coarse cell of Grad-CAM covers) is an empty field. The file is written under a temporary name
    and then renamed, so a file that exists is always complete (it marks the map as done).

    :param path: Path of the CSV file (map_path); its folder is created if needed.
    :param values: Map of shape (rows, columns).
    :param hz_edges: rows + 1 band edges in Hz (only the lower ones are written).
    :param s_edges: columns + 1 time edges in seconds (only the starts are written).
    """
    path = Path(path)
    table = pd.DataFrame(values, columns=[f"{start:.6g}" for start in s_edges[:-1]])
    table.insert(0, "hz", hz_edges[:-1])
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    table.to_csv(temporary, index=False)
    temporary.replace(path)
