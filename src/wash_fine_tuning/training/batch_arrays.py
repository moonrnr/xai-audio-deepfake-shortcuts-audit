from pathlib import Path

import numpy as np
import pandas as pd

from main_study_explainer.inputs.audio_file_path import audio_file_path
from main_study_scorer.audio.prepare_input import prepare_input
from main_study_scorer.audio.read_audio import read_audio
from wash_fine_tuning.config import EXPLAINER_MODEL, MAP_MODE, MAP_VERSION
from wash_fine_tuning.training.silent_columns import silent_columns


def batch_arrays(
    recordings: pd.DataFrame,
    audio_dir: str | Path,
    grid: dict,
    with_silent: bool = True,
    version: str = MAP_VERSION,
) -> dict:
    """The model inputs and the silent columns of a batch of recordings, without torch.

    Every recording is read in its version (default identity, with silence) and made into the
    model input of mode original (prepare_input: the first 64,600 samples, a short recording
    repeated), as for the maps of Stages 2 and 3. The silent columns (silent_columns) are
    measured once per recording and need no gradient.

    :param recordings: Rows with dataset and file_id.
    :param audio_dir: Folder with <dataset>/<version>/<file_id>.wav.
    :param grid: Grid of the penalty (penalty_matrices).
    :param with_silent: False = no silent columns (a training without the penalty, or the
        recordings without silence of the measurement).
    :param version: "identity" (with silence) or "trim_both" (without silence).
    :returns: {"inputs": float32 (recordings, samples), "silent": (recordings, grid columns), or
        None without silent columns}.
    """
    inputs, silent = [], []
    for recording in recordings.itertuples(index=False):
        waveform = read_audio(
            audio_file_path(audio_dir, recording.dataset, recording.file_id, version)
        )
        model_input = prepare_input(waveform, MAP_MODE, EXPLAINER_MODEL)
        inputs.append(np.asarray(model_input, dtype=np.float32))
        if with_silent:
            silent.append(silent_columns(waveform, len(model_input), grid))
    return {"inputs": np.stack(inputs), "silent": np.stack(silent) if with_silent else None}
