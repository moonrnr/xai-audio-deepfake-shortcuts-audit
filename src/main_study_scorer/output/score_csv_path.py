from pathlib import Path

from main_study_scorer.config import SCORES_NAME


def score_csv_path(scores_dir: str | Path, model: str, dataset: str) -> Path:
    """Path of the score file of one model and dataset.

    :param scores_dir: Folder of the score files.
    :param model: Name of the model, e.g. "aasist".
    :param dataset: Name of the dataset.
    :returns: <scores_dir>/<model>_<dataset>.csv.
    """
    return Path(scores_dir) / SCORES_NAME.format(model=model, dataset=dataset)
