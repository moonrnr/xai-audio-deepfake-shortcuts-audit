from pathlib import Path

import pandas as pd

from main_study_explainer.config import MODELS


def recordings_for_model(path: str | Path, model_name: str, limit: int | None) -> pd.DataFrame:
    """Recordings of the list (notebook 14a) that the model explains.

    Speech models take the speech recordings, SONICS models the songs (the datasets of the model
    in config.MODELS). file_id is read as text, because the In-the-Wild ids are numbers.

    :param path: CSV list of recordings with the columns of the 12a list (dataset, file_id, ...).
    :param model_name: Key of config.MODELS.
    :param limit: Only the first limit recordings of the model, or None for all.
    :returns: The recordings of the model in the order of the file, index 0, 1, ...
    """
    recordings = pd.read_csv(path, dtype={"file_id": str})
    chosen = recordings[recordings["dataset"].isin(MODELS[model_name]["datasets"])]
    if limit is not None:
        chosen = chosen.head(limit)
    return chosen.reset_index(drop=True)
