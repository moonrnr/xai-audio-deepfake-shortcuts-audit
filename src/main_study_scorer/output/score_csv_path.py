from pathlib import Path

from main_study_scorer.config import MODELS, SCORES_NAME


def score_csv_path(scores_dir: str | Path, model: str, dataset: str) -> Path:
    """Path of the score file of one model and dataset, in the folder of the model.

    :param scores_dir: Folder of the score files of all models.
    :param model: Name of the model (key of config.MODELS), e.g. "aasist".
    :param dataset: Name of the dataset.
    :returns: <scores_dir>/<folder of the model>/<model>_<dataset>.csv, e.g.
        <scores_dir>/01_aasist/aasist_01_asvspoof_2019.csv.
    """
    folder = MODELS[model]["folder"]
    return Path(scores_dir) / folder / SCORES_NAME.format(model=model, dataset=dataset)
