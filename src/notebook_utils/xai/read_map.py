from pathlib import Path

import numpy as np

from main_study_explainer.config import MODELS, SAMPLE_RATE_HZ
from main_study_explainer.output.map_path import map_path
from main_study_explainer.output.read_map_csv import read_map_csv
from notebook_utils.xai.config import MAX_HZ


def read_map(
    output_dir: str | Path,
    model_name: str,
    map_name: str,
    background: str | None,
    file_id: str,
    grid_name: str = "main",
    mode: str = "original",
    end_s: float | None = None,
) -> dict:
    """One map on the common grid with the edges of all its cells.

    The CSV file has only the lower band edges and the starts of the time steps; the last edges
    are MAX_HZ and the end of the model input (or end_s). The same works for a strip (one row or one
    column, Grad-CAM) and for empty cells (NaN).

    :param output_dir: Folder of the maps and logs (main_study_explainer_output).
    :param model_name: Key of config.MODELS.
    :param map_name: "occlusion", "ig", "grad_cam", "grad_cam_time" or "grad_cam_frequency".
    :param background: "zeros" or "noise"; None for Grad-CAM.
    :param file_id: File id as text.
    :param grid_name: "main" or "fine".
    :param mode: "original" or "full" (only "original" has a fixed input length).
    :param end_s: End of the last time step in seconds; None = the end of the model input of the
        mode original. The mode full needs the length of the recording here.
    :returns: {"values": (rows, columns), "hz_edges": rows + 1, "s_edges": columns + 1}.
    """
    path = map_path(output_dir, model_name, map_name, background, grid_name, mode, file_id, ".csv")
    values, hz_starts, s_starts = read_map_csv(path)
    if end_s is None:
        end_s = MODELS[model_name]["input_samples"] / SAMPLE_RATE_HZ
    return {
        "values": values,
        "hz_edges": np.append(hz_starts, MAX_HZ),
        "s_edges": np.append(s_starts, end_s),
    }
