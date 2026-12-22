from pathlib import Path

import numpy as np


def write_raw_npz(path: str | Path, raw: np.ndarray, axes: dict) -> None:
    """Write a raw result (exactly what the method returned, before the common grid) as a small
    compressed .npz file: the values as float32 under "raw", and the edges or positions of its
    axes where they are known (e.g. "hz_edges", "s_edges").

    :param path: Path of the .npz file (map_path); its folder is created if needed.
    :param raw: Raw result, any shape.
    :param axes: Name -> 1-D array of the axis values.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {name: np.asarray(value, dtype=np.float32) for name, value in axes.items()}
    np.savez_compressed(path, raw=np.asarray(raw, dtype=np.float32), **arrays)
