from pathlib import Path

import pandas as pd

from main_study_explainer.output.map_path import map_path
from notebook_utils.xai.read_explainer_log import read_explainer_log


def pilot_recordings(
    output_dir: str | Path, model_names: list[str], map_name: str, backgrounds: list
) -> pd.DataFrame:
    """Recordings that have an ok map of every model for every background.

    A recording counts for a model if its log has an ok row and the map file exists for each
    background. Recordings that only some models explained (e.g. from a longer earlier run) are
    left out.

    :param output_dir: Folder of the maps and logs (main_study_explainer_output).
    :param model_names: Models of one type (all speech models or all SONICS models).
    :param map_name: "occlusion", "ig", "grad_cam", "grad_cam_time" or "grad_cam_frequency".
    :param backgrounds: e.g. ["zeros", "noise"]; [None] for Grad-CAM (no background).
    :returns: Columns dataset, file_id, label and score_<model> (score of the recording) for
        every model, in the order of the log of the first model.
    """
    wanted = [background or "" for background in backgrounds]
    chosen = None
    for model_name in model_names:
        log = read_explainer_log(output_dir, model_name)
        log = log[(log["map"] == map_name) & log["background"].isin(wanted)]
        exists = [
            map_path(
                output_dir,
                model_name,
                map_name,
                row.background or None,
                "main",
                "original",
                row.file_id,
                ".csv",
            ).is_file()
            for row in log.itertuples()
        ]
        log = log[exists]
        complete = log.groupby(["dataset", "file_id"])["background"].transform("nunique")
        log = log[complete == len(wanted)].drop_duplicates(["dataset", "file_id"])
        scores = log[["dataset", "file_id", "label", "score_recording"]].rename(
            columns={"score_recording": f"score_{model_name}"}
        )
        chosen = (
            scores if chosen is None else chosen.merge(scores, on=["dataset", "file_id", "label"])
        )
    return chosen.reset_index(drop=True)
