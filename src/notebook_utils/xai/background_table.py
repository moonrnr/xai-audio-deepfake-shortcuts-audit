from pathlib import Path

import numpy as np
import pandas as pd

from notebook_utils.xai.read_map import read_map
from notebook_utils.xai.spearman_maps import spearman_maps


def background_table(
    recordings: pd.DataFrame, model_names: list[str], output_dir: str | Path, map_name: str
) -> pd.DataFrame:
    """One row per model and recording: Spearman correlation between the map with the zeros
    background and the map with the noise background (do both show the same places?).

    :param recordings: pilot_recordings (dataset, file_id, label).
    :param model_names: Models that explained these recordings.
    :param output_dir: Folder of the maps and logs (main_study_explainer_output).
    :param map_name: "occlusion" or "ig" (the methods with a background).
    :returns: Columns model, dataset, file_id, label, spearman, n_cells (cells used).
    """
    rows = []
    for model_name in model_names:
        for recording in recordings.itertuples():
            zeros, noise = (
                read_map(output_dir, model_name, map_name, background, recording.file_id)["values"]
                for background in ("zeros", "noise")
            )
            rows.append(
                {
                    "model": model_name,
                    "dataset": recording.dataset,
                    "file_id": recording.file_id,
                    "label": recording.label,
                    "spearman": spearman_maps(zeros, noise),
                    "n_cells": int((~np.isnan(zeros) & ~np.isnan(noise)).sum()),
                }
            )
    return pd.DataFrame(rows)
