from pathlib import Path

import numpy as np
import pandas as pd

from notebook_utils.xai.read_explainer_log import read_explainer_log
from notebook_utils.xai.read_map import read_map
from notebook_utils.xai.read_raw import read_raw


def edge_table(
    recordings: pd.DataFrame,
    model_names: list[str],
    output_dir: str | Path,
    raw_dir: str | Path,
    backgrounds: list[str],
) -> pd.DataFrame:
    """One row per occlusion map: the largest absolute value in the dropped edge of the raw
    result next to the largest absolute value of the map and the score of the recording.

    captum's windows start at bin 0 and frame 0, so the raw result has an extra row (the
    Nyquist bin alone) and, for SONICS, an extra column (the frame after the last full step).
    The map drops them (occlusion_map).

    :param recordings: pilot_recordings (dataset, file_id, label).
    :param model_names: Models that explained these recordings.
    :param output_dir: Folder of the maps and logs (main_study_explainer_output).
    :param raw_dir: Folder of the raw results (outputs/main_study/main_study_explainer_raw).
    :param backgrounds: e.g. ["zeros", "noise"].
    :returns: Columns model, dataset, file_id, label, background, score_recording, map_abs_max,
        edge_row_abs_max, edge_column_abs_max (NaN without an extra column), edge_to_map
        (largest edge value / map_abs_max).
    """
    rows = []
    for model_name in model_names:
        log = read_explainer_log(output_dir, model_name).set_index(["file_id", "map", "background"])
        for recording in recordings.itertuples():
            for background in backgrounds:
                values = read_map(
                    output_dir, model_name, "occlusion", background, recording.file_id
                )["values"]
                raw = read_raw(raw_dir, model_name, "occlusion", background, recording.file_id)
                raw = raw["raw"]
                n_rows, n_columns = values.shape
                row_max = float(np.abs(raw[n_rows:, :]).max())
                has_column = raw.shape[1] > n_columns
                column_max = float(np.abs(raw[:, n_columns:]).max()) if has_column else np.nan
                map_max = float(np.nanmax(np.abs(values)))
                rows.append(
                    {
                        "model": model_name,
                        "dataset": recording.dataset,
                        "file_id": recording.file_id,
                        "label": recording.label,
                        "background": background,
                        "score_recording": log.loc[
                            (recording.file_id, "occlusion", background), "score_recording"
                        ],
                        "map_abs_max": map_max,
                        "edge_row_abs_max": row_max,
                        "edge_column_abs_max": column_max,
                        "edge_to_map": np.nanmax([row_max, column_max]) / map_max,
                    }
                )
    return pd.DataFrame(rows)
