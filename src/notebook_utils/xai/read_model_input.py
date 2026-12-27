from pathlib import Path

import numpy as np

from main_study_explainer.inputs.audio_file_path import audio_file_path
from main_study_scorer.audio.prepare_input import prepare_input
from main_study_scorer.audio.read_audio import read_audio


def read_model_input(
    audio_dir: str | Path,
    dataset: str,
    file_id: str,
    model_name: str,
    variant: str = "identity",
    mode: str = "original",
) -> tuple[np.ndarray, np.ndarray]:
    """The whole recording and exactly what the model gets (prepare_input).

    Mode "original": speech = the first 64,600 samples, a short recording repeated; SONICS = the
    window that starts at 3/4 of the surplus, divided by its standard deviation. Mode "full"
    (speech only): the whole recording, not cut and not repeated.

    :param audio_dir: Folder with the dataset folders (outputs/main_study/modified_files).
    :param dataset: Dataset of the recording, e.g. "01_asvspoof_2019".
    :param file_id: File id as text.
    :param model_name: Key of config.MODELS.
    :param variant: Version of the recording, a run of the modification study (e.g. "trim_both");
        "identity" = the unmodified recording.
    :param mode: "original" or "full" (SONICS has only "original").
    :returns: (whole recording, model input), both 1-D.
    """
    waveform = read_audio(audio_file_path(audio_dir, dataset, file_id, variant))
    return waveform, prepare_input(waveform, mode, model_name)
