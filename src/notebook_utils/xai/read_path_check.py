from pathlib import Path

import pandas as pd

from main_study_explainer.config import CHECK_PATH_NAME, MODELS


def read_path_check(
    output_dir: str | Path, model_name: str, mode: str = "original"
) -> pd.DataFrame:
    """The table of --check-path of one model: the score on the way from the background to the
    recording (background + a x (recording - background)).

    :param output_dir: Folder of the run with --check-path (main_study_explainer_output_run_02).
    :param model_name: Key of config.MODELS.
    :param mode: "original" or "full".
    :returns: Columns model, dataset, file_id (as text), label, background, alpha, score.
    """
    path = Path(output_dir) / MODELS[model_name]["folder"]
    path = path / CHECK_PATH_NAME.format(model=model_name, mode=mode)
    table = pd.read_csv(path, dtype={"file_id": str})
    return table.assign(model=model_name)[["model", *table.columns]]
