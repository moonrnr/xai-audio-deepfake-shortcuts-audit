from pathlib import Path

import numpy as np
import pandas as pd

from notebook_utils.xai.read_map import read_map
from notebook_utils.xai.spearman_maps import spearman_maps


def similarity_table(
    recordings: pd.DataFrame,
    model_names: list[str],
    maps_dir: str | Path,
    first_map: str,
    second_map: str,
    backgrounds: list,
    second_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Do two methods find the same important places? Spearman correlation of the absolute
    values of two maps of the same model, recording and background.

    Absolute values: only the importance counts, not the direction (sign) of a cell.

    :param recordings: pilot_recordings (dataset, file_id, label).
    :param model_names: Models that explained these recordings.
    :param maps_dir: Folder of the maps (main_study_explainer_output).
    :param first_map: e.g. "ig".
    :param second_map: e.g. "occlusion".
    :param backgrounds: e.g. ["zeros", "noise"].
    :param second_dir: Folder of the second map if it is in another run (e.g. IG with 500 steps
        in main_study_explainer_output_run_02); None = maps_dir, as before.
    :returns: Columns model, dataset, file_id, label, background, spearman (1 = the same order of
        importance, 0 = no relation), n_cells.
    """
    pairs = [(maps_dir, first_map), (second_dir or maps_dir, second_map)]
    rows = []
    for model_name in model_names:
        for recording in recordings.itertuples():
            for background in backgrounds:
                first, second = (
                    np.abs(
                        read_map(folder, model_name, name, background, recording.file_id)["values"]
                    )
                    for folder, name in pairs
                )
                both = ~np.isnan(first) & ~np.isnan(second)
                rows.append(
                    {
                        "model": model_name,
                        "dataset": recording.dataset,
                        "file_id": recording.file_id,
                        "label": recording.label,
                        "background": background or "",
                        "spearman": spearman_maps(first, second),
                        "n_cells": int(both.sum()),
                    }
                )
    return pd.DataFrame(rows)
