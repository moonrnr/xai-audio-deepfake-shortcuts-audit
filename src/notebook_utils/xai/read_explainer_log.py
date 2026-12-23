from pathlib import Path

import pandas as pd

from main_study_explainer.config import LOG_NAME, MODELS


def read_explainer_log(output_dir: str | Path, model_name: str) -> pd.DataFrame:
    """Rows of the explainer log of one model whose map was written (status ok).

    file_id is read as text (the In-the-Wild ids are numbers) and an empty background
    (Grad-CAM) as "". A map that was computed more than once keeps its last row.

    :param output_dir: Folder of the maps and logs (main_study_explainer_output).
    :param model_name: Key of config.MODELS.
    :returns: The ok rows, index 0, 1, ...
    """
    path = Path(output_dir) / MODELS[model_name]["folder"] / LOG_NAME.format(model=model_name)
    log = pd.read_csv(path, dtype={"file_id": str, "background": str})
    log["background"] = log["background"].fillna("")
    log = log[log["status"] == "ok"]
    log = log.drop_duplicates(["dataset", "file_id", "map", "background"], keep="last")
    return log.reset_index(drop=True)
