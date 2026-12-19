from pathlib import Path

from main_study_scorer.config import LOG_NAME, MODELS


def log_csv_path(scores_dir: str | Path, model: str, dataset: str) -> Path:
    """Path of the log file of one model and dataset, next to its score file.

    :param scores_dir: Folder of the score files of all models.
    :param model: Name of the model (key of config.MODELS), e.g. "aasist".
    :param dataset: Name of the dataset.
    :returns: <scores_dir>/<folder of the model>/<model>_<dataset>_scorer_log.csv, e.g.
        <scores_dir>/01_aasist/aasist_01_asvspoof_2019_scorer_log.csv.
    """
    folder = MODELS[model]["folder"]
    return Path(scores_dir) / folder / LOG_NAME.format(model=model, dataset=dataset)
