from pathlib import Path

import pandas as pd

from wash_fine_tuning.config import DATASET


def read_random_recordings(path: str | Path) -> pd.DataFrame:
    """The random recordings of ASVspoof 2019 LA in the list of notebook 15a (selection random,
    not the examples): 25 bona fide and 25 spoof.

    :param path: The list of notebook 15a (15a_xai_recordings.csv).
    :returns: The rows in the order of the file (file_id as text), index 0, 1, ...
    """
    recordings = pd.read_csv(path, dtype={"file_id": str})
    chosen = (recordings["dataset"] == DATASET) & (recordings["selection"] == "random")
    return recordings[chosen].reset_index(drop=True)
