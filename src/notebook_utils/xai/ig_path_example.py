from pathlib import Path

import pandas as pd

from main_study_explainer.background.make_background import make_background
from notebook_utils.xai.read_explainer_log import read_explainer_log
from notebook_utils.xai.read_model_input import read_model_input
from notebook_utils.xai.spectrogram_db import spectrogram_db


def ig_path_example(
    recording: pd.Series,
    model_name: str,
    audio_dir: str | Path,
    maps_dir: str | Path,
    backgrounds: list[str],
    shares: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0),
    frames_per_column: int = 5,
) -> dict:
    """Everything for the figure "how IG works": a few points of the way from the background to
    the recording, for every background.

    A point of the way is background + share * (model input - background). The STFT is linear,
    so its spectrogram is the same as the way IG takes in the STFT. All spectrograms are in dB
    relative to the model input. The score is known only at 0 % (score of the background) and
    100 % (score of the recording), from the log; the other points get None.

    :param recording: Row of pilot_recordings (dataset, file_id, label).
    :param model_name: Model whose log gives the scores.
    :param audio_dir: Folder with the dataset folders (outputs/main_study/modified_files).
    :param maps_dir: Folder of the maps and logs (main_study_explainer_output).
    :param backgrounds: e.g. ["zeros", "noise"].
    :param shares: Points of the way (0 = background only, 1 = the recording).
    :param frames_per_column: Spectrogram frames averaged into one column (display only).
    :returns: {"shares", "backgrounds", "spectrograms": {background: [one per share]},
        "scores": {background: [score or None per share]}}.
    """
    waveform, model_input = read_model_input(
        audio_dir, recording["dataset"], recording["file_id"], model_name
    )
    log = read_explainer_log(maps_dir, model_name).set_index(["file_id", "map", "background"])
    spectrograms, scores = {}, {}
    for background in backgrounds:
        fill = make_background(waveform, "original", model_name, background)
        spectrograms[background] = [
            spectrogram_db(fill + share * (model_input - fill), frames_per_column, model_input)
            for share in shares
        ]
        entry = log.loc[(recording["file_id"], "ig", background)]
        ends = {0.0: entry["score_background"], 1.0: entry["score_recording"]}
        scores[background] = [ends.get(share) for share in shares]
    return {
        "shares": list(shares),
        "backgrounds": list(backgrounds),
        "spectrograms": spectrograms,
        "scores": scores,
    }
