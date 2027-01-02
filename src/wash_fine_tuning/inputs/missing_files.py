from pathlib import Path

import pandas as pd

from main_study_explainer.inputs.audio_file_path import audio_file_path
from wash_fine_tuning.config import VERSIONS


def missing_files(
    audio_dir: str | Path, recordings: pd.DataFrame, repo: str | Path, model_config: dict
) -> list[Path]:
    """Files the program needs that are not there: the WAV file of every recording in every
    version (identity and trim_both), in the folder of its dataset, the config and the weights.

    :param audio_dir: Folder with <dataset>/<version>/<file_id>.wav.
    :param recordings: The recordings (dataset, file_id).
    :param repo: Folder of the authors' repository.
    :param model_config: config.MODEL.
    :returns: The missing paths (empty if everything is there).
    """
    needed = [
        audio_file_path(audio_dir, recording.dataset, recording.file_id, version)
        for version in VERSIONS
        for recording in recordings.itertuples(index=False)
    ]
    needed += [Path(repo) / model_config["config"], Path(repo) / model_config["weights"]]
    return [path for path in needed if not path.is_file()]
