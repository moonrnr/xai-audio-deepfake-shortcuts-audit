from pathlib import Path

from main_study_explainer.inputs.audio_file_path import audio_file_path
from wash_fine_tuning.config import DATASET, VERSIONS


def missing_files(
    audio_dir: str | Path, file_ids: list[str], repo: str | Path, model_config: dict
) -> list[Path]:
    """Files the program needs that are not there: the WAV file of every recording in every
    version (identity and trim_both), the config and the weights of the model.

    :param audio_dir: Folder with <dataset>/<version>/<file_id>.wav.
    :param file_ids: The recordings (list D).
    :param repo: Folder of the authors' repository.
    :param model_config: config.MODELS[model].
    :returns: The missing paths (empty if everything is there).
    """
    needed = [
        audio_file_path(audio_dir, DATASET, file_id, version)
        for version in VERSIONS
        for file_id in file_ids
    ]
    needed += [Path(repo) / model_config["config"], Path(repo) / model_config["weights"]]
    return [path for path in needed if not path.is_file()]
