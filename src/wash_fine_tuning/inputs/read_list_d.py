from pathlib import Path

import pandas as pd

from wash_fine_tuning.config import DATASET, FILE_ID_PREFIX, LIST_D_PER_LABEL


def read_list_d(path: str | Path) -> pd.DataFrame:
    """List D (plan, section 3): the recordings of ASVspoof 2019 LA in the list of notebook 12a.

    :param path: The list of notebook 12a (main_study_recordings.csv).
    :returns: The rows of DATASET in the order of the file (file_id as text), index 0, 1, ...
    :raises ValueError: If there are not LIST_D_PER_LABEL bona fide and LIST_D_PER_LABEL spoof
        recordings, another label, a file_id twice or a file_id without FILE_ID_PREFIX.
    """
    recordings = pd.read_csv(path, dtype={"file_id": str})
    list_d = recordings[recordings["dataset"] == DATASET].reset_index(drop=True)
    counts = list_d["label"].value_counts().to_dict()
    if counts != {"bonafide": LIST_D_PER_LABEL, "spoof": LIST_D_PER_LABEL}:
        raise ValueError(
            f"{path}: list D must have {LIST_D_PER_LABEL} + {LIST_D_PER_LABEL} "
            f"recordings, it has {counts}"
        )
    if list_d["file_id"].duplicated().any():
        raise ValueError(f"{path}: a file_id of list D appears twice")
    if not list_d["file_id"].str.startswith(FILE_ID_PREFIX).all():
        raise ValueError(f"{path}: every file_id of list D must start with {FILE_ID_PREFIX}")
    return list_d
