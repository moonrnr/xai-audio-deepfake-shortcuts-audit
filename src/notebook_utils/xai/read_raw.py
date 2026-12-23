from pathlib import Path

import numpy as np

from main_study_explainer.output.map_path import map_path


def read_raw(
    raw_dir: str | Path,
    model_name: str,
    map_name: str,
    background: str | None,
    file_id: str,
    grid_name: str = "main",
    mode: str = "original",
) -> dict[str, np.ndarray]:
    """One raw result (.npz of --save-raw): exactly what the method returned, before the grid.

    :param raw_dir: Folder of the raw results (outputs/main_study/main_study_explainer_raw).
    :param model_name: Key of config.MODELS.
    :param map_name: "occlusion", "ig", "grad_cam", "grad_cam_time" or "grad_cam_frequency".
    :param background: "zeros" or "noise"; None for Grad-CAM.
    :param file_id: File id as text.
    :param grid_name: "main" or "fine".
    :param mode: "original" or "full".
    :returns: Name -> array: "raw" and the axes the explainer saved (e.g. "hz_start").
    """
    path = map_path(raw_dir, model_name, map_name, background, grid_name, mode, file_id, ".npz")
    with np.load(path) as data:
        return {name: data[name] for name in data.files}
