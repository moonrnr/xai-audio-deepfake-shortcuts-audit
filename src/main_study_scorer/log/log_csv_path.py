from pathlib import Path

from main_study_scorer.config import LOG_NAME


def log_csv_path(scores_dir: str | Path, model: str, dataset: str) -> Path:
    """Path of the log file of one model and dataset, next to its score file.

    :param scores_dir: Folder of the score files.
    :param model: Name of the model, e.g. "aasist".
    :param dataset: Name of the dataset.
    :returns: <scores_dir>/<model>_<dataset>_scorer_log.csv.
    """
    return Path(scores_dir) / LOG_NAME.format(model=model, dataset=dataset)
