from pathlib import Path

import pandas as pd

from notebook_utils.xai.map_peaks import map_peaks
from notebook_utils.xai.read_explainer_log import read_explainer_log
from notebook_utils.xai.read_map import read_map


def summary_table(
    recordings: pd.DataFrame,
    model_names: list[str],
    output_dir: str | Path,
    map_name: str,
    backgrounds: list,
) -> pd.DataFrame:
    """One row per model, recording and background: values of the log and peaks of the map.

    :param recordings: pilot_recordings (dataset, file_id, label).
    :param model_names: Models that explained these recordings.
    :param output_dir: Folder of the maps and logs (main_study_explainer_output).
    :param map_name: "occlusion", "ig", "grad_cam", "grad_cam_time" or "grad_cam_frequency".
    :param backgrounds: e.g. ["zeros", "noise"]; [None] for Grad-CAM.
    :returns: Columns model, dataset, file_id, label, background, seconds, score_recording,
        score_background and the columns of map_peaks.
    """
    rows = []
    for model_name in model_names:
        log = read_explainer_log(output_dir, model_name).set_index(["file_id", "map", "background"])
        for recording in recordings.itertuples():
            for background in backgrounds:
                entry = log.loc[(recording.file_id, map_name, background or "")]
                one_map = read_map(output_dir, model_name, map_name, background, recording.file_id)
                rows.append(
                    {
                        "model": model_name,
                        "dataset": recording.dataset,
                        "file_id": recording.file_id,
                        "label": recording.label,
                        "background": background or "",
                        "seconds": entry["seconds"],
                        "score_recording": entry["score_recording"],
                        "score_background": entry["score_background"],
                        **map_peaks(one_map["values"], one_map["hz_edges"], one_map["s_edges"]),
                    }
                )
    return pd.DataFrame(rows)
