from pathlib import Path

import numpy as np
import pandas as pd

from notebook_utils.xai.abs_sum_to_shape import abs_sum_to_shape
from notebook_utils.xai.read_map import read_map
from notebook_utils.xai.spearman_maps import spearman_maps


def grad_cam_similarity_table(
    recordings: pd.DataFrame,
    model_names: list[str],
    maps_dir: str | Path,
    map_name: str,
    backgrounds: list[str],
    other_map: str = "occlusion",
) -> pd.DataFrame:
    """Do Grad-CAM and another method find the same important places? Spearman correlation of
    the absolute values, one row per model, recording and background of the other method.

    A Grad-CAM map with only time or only frequency is compared with the other map added up over
    the missing axis (abs_sum_to_shape), so the comparison is coarser there.

    :param recordings: pilot_recordings (dataset, file_id, label).
    :param model_names: Models that explained these recordings.
    :param maps_dir: Folder of the maps (main_study_explainer_output).
    :param map_name: "grad_cam", "grad_cam_time" or "grad_cam_frequency".
    :param backgrounds: Backgrounds of the other method, e.g. ["zeros", "noise"].
    :param other_map: e.g. "occlusion".
    :returns: Columns model, dataset, file_id, label, axis ("time + frequency", "time" or
        "frequency"), background, spearman, n_cells.
    """
    rows = []
    for model_name in model_names:
        for recording in recordings.itertuples():
            grad_cam = read_map(maps_dir, model_name, map_name, None, recording.file_id)["values"]
            n_rows, n_columns = grad_cam.shape
            axis = "time + frequency" if n_rows > 1 and n_columns > 1 else "time"
            axis = "frequency" if n_columns == 1 else axis
            for background in backgrounds:
                other = read_map(maps_dir, model_name, other_map, background, recording.file_id)
                other = abs_sum_to_shape(other["values"], grad_cam.shape)
                rows.append(
                    {
                        "model": model_name,
                        "dataset": recording.dataset,
                        "file_id": recording.file_id,
                        "label": recording.label,
                        "axis": axis,
                        "background": background,
                        "spearman": spearman_maps(np.abs(grad_cam), other),
                        "n_cells": int((~np.isnan(grad_cam) & ~np.isnan(other)).sum()),
                    }
                )
    return pd.DataFrame(rows)
