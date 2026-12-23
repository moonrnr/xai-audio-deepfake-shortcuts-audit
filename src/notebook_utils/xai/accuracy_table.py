from pathlib import Path

import numpy as np
import pandas as pd

from notebook_utils.xai.read_explainer_log import read_explainer_log
from notebook_utils.xai.read_map import read_map


def accuracy_table(
    recordings: pd.DataFrame,
    model_names: list[str],
    maps_dir: str | Path,
    map_name: str,
    backgrounds: list[str],
) -> pd.DataFrame:
    """How exact every IG map is: the score difference next to the sum of the map.

    The numbers come from the log; map_sum_csv is the sum of the saved CSV map, to check that it
    is the same map as in the log.

    :param recordings: pilot_recordings (dataset, file_id, label).
    :param model_names: Models that explained these recordings.
    :param maps_dir: Folder of the maps and logs (main_study_explainer_output).
    :param map_name: "ig".
    :param backgrounds: e.g. ["zeros", "noise"].
    :returns: Columns model, dataset, file_id, label, background, score_recording,
        score_background, score_difference, map_sum, map_sum_csv, error (convergence delta),
        abs_sum (sum of the absolute values of the map).
    """
    rows = []
    for model_name in model_names:
        log = read_explainer_log(maps_dir, model_name).set_index(["file_id", "map", "background"])
        for recording in recordings.itertuples():
            for background in backgrounds:
                entry = log.loc[(recording.file_id, map_name, background)]
                values = read_map(maps_dir, model_name, map_name, background, recording.file_id)[
                    "values"
                ]
                rows.append(
                    {
                        "model": model_name,
                        "dataset": recording.dataset,
                        "file_id": recording.file_id,
                        "label": recording.label,
                        "background": background,
                        "score_recording": entry["score_recording"],
                        "score_background": entry["score_background"],
                        "score_difference": entry["score_recording"] - entry["score_background"],
                        "map_sum": entry["map_sum"],
                        "map_sum_csv": np.nansum(values),
                        "error": entry["convergence_delta"],
                        "abs_sum": np.nansum(np.abs(values)),
                    }
                )
    return pd.DataFrame(rows)
