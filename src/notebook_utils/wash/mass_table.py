from pathlib import Path

import numpy as np
import pandas as pd

from main_study_explainer.config import SAMPLE_RATE_HZ
from main_study_explainer.output.read_map_csv import read_map_csv
from notebook_utils.xai.column_overlap import column_overlap
from notebook_utils.xai.read_model_input import read_model_input
from notebook_utils.xai.silence_share import silence_share
from notebook_utils.xai.speech_bound_times import speech_bound_times
from notebook_utils.xai.speech_intervals import speech_intervals


def mass_table(
    recordings: pd.DataFrame, maps_dir: str | Path, model: str, audio_dir: str | Path
) -> pd.DataFrame:
    """Mass and equal share of every Grad-CAM map of one model, computed as in notebook 16a
    (shortcut_share_table): the share of the importance on the silence (silence_share) and the
    part of the time of the model input that is silent.

    The model input is the one of AASIST in mode original (both models get the same input). A
    recording without a map file is left out.

    :param recordings: Rows with dataset, file_id, label.
    :param maps_dir: Folder with one map <file_id>.csv per recording (grad_cam_main_original).
    :param model: "aasist_l" or "aasist" (written into the column model).
    :param audio_dir: Folder with <dataset>/identity/<file_id>.wav.
    :returns: Columns model, file_id, label, mass_pct, equal_share_pct (in %), one row per map.
    """
    rows = []
    for recording in recordings.itertuples():
        path = Path(maps_dir) / f"{recording.file_id}.csv"
        if not path.is_file():
            continue
        waveform, model_input = read_model_input(
            audio_dir, recording.dataset, recording.file_id, "aasist"
        )
        end_s = len(model_input) / SAMPLE_RATE_HZ
        speech = speech_intervals(speech_bound_times(waveform, len(model_input)), end_s)
        values, _, s_starts = read_map_csv(path)
        rows.append(
            {
                "model": model,
                "file_id": recording.file_id,
                "label": recording.label,
                "mass_pct": silence_share(values, np.append(s_starts, end_s), speech),
                "equal_share_pct": 100 * (1 - column_overlap([0.0, end_s], speech)[0]),
            }
        )
    return pd.DataFrame(rows, columns=["model", "file_id", "label", "mass_pct", "equal_share_pct"])
