from pathlib import Path

import numpy as np
import pandas as pd

from notebook_utils.xai.importance_shares import importance_shares
from notebook_utils.xai.random_grid_map import random_grid_map
from notebook_utils.xai.read_map import read_map
from notebook_utils.xai.read_model_input import read_model_input
from notebook_utils.xai.silence_columns import silence_columns
from notebook_utils.xai.speech_bound_times import speech_bound_times


def importance_table(
    recordings: pd.DataFrame,
    model_names: list[str],
    maps_dir: str | Path,
    map_name: str,
    backgrounds: list,
    audio_dir: str | Path | None = None,
) -> pd.DataFrame:
    """One row per model, recording and background: how strong the map is and how much of its
    importance lies in the silence.

    abs_sum = sum of the absolute values of the map (a share says nothing about the strength).
    silence_time_share = % of the time steps that are silence (silence_columns);
    silence_importance_share = % of the importance in these time steps (importance_shares).

    :param recordings: pilot_recordings (dataset, file_id, label).
    :param model_names: Models that explained these recordings.
    :param maps_dir: Folder of the maps (main_study_explainer_output).
    :param map_name: "occlusion", "ig", "grad_cam", "grad_cam_time", "grad_cam_frequency" or
        "random" (random_grid_map with the file_id, not read from a file; backgrounds [None]).
    :param backgrounds: e.g. ["zeros", "noise"]; [None] for Grad-CAM.
    :param audio_dir: Folder with the dataset folders for the speech bounds; None = no silence
        columns (songs get NaN).
    :returns: Columns model, dataset, file_id, label, background, abs_sum, silence_time_share,
        silence_importance_share.
    """
    rows = []
    for model_name in model_names:
        for recording in recordings.itertuples():
            silence = None
            if audio_dir is not None:
                waveform, model_input = read_model_input(
                    audio_dir, recording.dataset, recording.file_id, model_name
                )
                bound_times = speech_bound_times(waveform, len(model_input))
            for background in backgrounds:
                if map_name == "random":
                    one_map = random_grid_map(model_name, recording.file_id)
                else:
                    one_map = read_map(
                        maps_dir, model_name, map_name, background, recording.file_id
                    )
                if audio_dir is not None:
                    silence = silence_columns(one_map["s_edges"], bound_times)
                shares = importance_shares(one_map["values"], "time")
                rows.append(
                    {
                        "model": model_name,
                        "dataset": recording.dataset,
                        "file_id": recording.file_id,
                        "label": recording.label,
                        "background": background or "",
                        "abs_sum": np.nansum(np.abs(one_map["values"])),
                        "silence_time_share": np.nan if silence is None else 100 * silence.mean(),
                        "silence_importance_share": (
                            np.nan if silence is None else shares[silence].sum()
                        ),
                    }
                )
    return pd.DataFrame(rows)
