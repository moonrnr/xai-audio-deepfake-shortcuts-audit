from pathlib import Path

import pandas as pd

from wash_fine_tuning.config import LABELS, RECORDING_COLUMNS


def read_recordings(path: str | Path) -> pd.DataFrame:
    """The list of recordings of a command (--recordings), e.g. a list of notebook 19b.

    :param path: CSV file with at least the columns dataset, file_id and label.
    :returns: All rows in the order of the file (file_id as text), index 0, 1, ...
    :raises ValueError: If a column is missing, the list is empty, a label is not bonafide or
        spoof, or a recording (dataset and file_id) appears twice.
    """
    recordings = pd.read_csv(path, dtype={"file_id": str})
    missing = [column for column in RECORDING_COLUMNS if column not in recordings.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    if recordings.empty:
        raise ValueError(f"{path}: the list has no recordings")
    wrong = sorted(set(recordings["label"]) - set(LABELS))
    if wrong:
        raise ValueError(f"{path}: unknown labels {wrong}, expected {LABELS}")
    if recordings.duplicated(["dataset", "file_id"]).any():
        raise ValueError(f"{path}: a recording (dataset, file_id) appears twice")
    return recordings.reset_index(drop=True)
