from pathlib import Path

import numpy as np
import pandas as pd

from main_study_explainer.config import MODELS, SAMPLE_RATE_HZ
from notebook_utils.xai.column_overlap import column_overlap
from notebook_utils.xai.config import SHORTCUT_LOW_HZ
from notebook_utils.xai.high_band_share import high_band_share
from notebook_utils.xai.read_map import read_map
from notebook_utils.xai.read_model_input import read_model_input
from notebook_utils.xai.silence_share import silence_share
from notebook_utils.xai.speech_bound_times import speech_bound_times
from notebook_utils.xai.speech_intervals import speech_intervals


def shortcut_share_table(
    recordings: pd.DataFrame,
    model_names: list[str],
    maps_dir: str | Path,
    maps: list[tuple[str, str | None]],
    audio_dir: str | Path,
    mode: str = "original",
) -> pd.DataFrame:
    """One row per map: the share of its importance on the shortcut and the equal share.

    - Speech: shortcut = the silence before the start and after the end of speech, in every
      copy of a repeated recording (silence_share). Equal share = the part of the time of the
      model input that is silent.
    - Songs (SONICS): shortcut = the bands from 3000 Hz up, only the time of the song
      (high_band_share). Equal share = the part of the bands that lie there (10 of 16).

    The last time edge of a map is set to the end of the model input of this recording. In mode
    original it is the same as in the file; in mode full every recording has its own length.

    :param recordings: Rows with dataset, file_id, label (e.g. the random part of the 15a list).
    :param model_names: Models whose maps are read (all speech or all SONICS).
    :param maps_dir: Folder of the maps (e.g. main_study_explainer_output_run_03).
    :param maps: (map name, background) pairs, e.g. config.SHORTCUT_MAPS["speech"].
    :param audio_dir: Folder with the dataset folders (outputs/main_study/modified_files).
    :param mode: "original" or "full" (SONICS: only "original").
    :returns: Columns model, dataset, file_id, label, method, background, share, equal_share.
    """
    rows = []
    for model_name in model_names:
        is_song = MODELS[model_name].get("input") == "sonics"
        for recording in recordings.itertuples():
            waveform, model_input = read_model_input(
                audio_dir, recording.dataset, recording.file_id, model_name, mode=mode
            )
            end_s = len(model_input) / SAMPLE_RATE_HZ
            if is_song:
                song_end_s = min(len(waveform), len(model_input)) / SAMPLE_RATE_HZ
            else:
                speech = speech_intervals(speech_bound_times(waveform, len(model_input)), end_s)
                equal_share = 100 * (1 - column_overlap([0.0, end_s], speech)[0])
            for map_name, background in maps:
                one_map = read_map(
                    maps_dir, model_name, map_name, background, recording.file_id, mode=mode
                )
                s_edges = np.append(one_map["s_edges"][:-1], end_s)
                if is_song:
                    share = high_band_share(
                        one_map["values"], s_edges, one_map["hz_edges"], song_end_s
                    )
                    lows = np.asarray(one_map["hz_edges"][:-1])
                    equal_share = 100 * np.mean(lows >= SHORTCUT_LOW_HZ)
                else:
                    share = silence_share(one_map["values"], s_edges, speech)
                rows.append(
                    {
                        "model": model_name,
                        "dataset": recording.dataset,
                        "file_id": recording.file_id,
                        "label": recording.label,
                        "method": map_name,
                        "background": background or "",
                        "share": share,
                        "equal_share": equal_share,
                    }
                )
    return pd.DataFrame(rows)
