from pathlib import Path

import pandas as pd

from main_study_runner.config import (
    DATASETS,
    RECORDING_COLUMNS,
    RECORDINGS_PER_DATASET,
    RESAMPLE_VIA_VALUES_HZ,
)


def read_recordings(path: str | Path) -> pd.DataFrame:
    """Read the list of recordings of notebook 12a and check it.

    :param path: Path of main_study_recordings.csv.
    :returns: The list with file_id as text and resample_via_hz as int, in the order of the file.
    :raises FileNotFoundError: If the file does not exist.
    :raises ValueError: If a column is missing, a dataset is unknown or does not have
        RECORDINGS_PER_DATASET recordings, a file_id appears twice in a dataset or
        resample_via_hz has another value than RESAMPLE_VIA_VALUES_HZ.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"list of recordings not found: {path}")
    recordings = pd.read_csv(path, dtype={"file_id": str, "path": str})

    missing = [column for column in RECORDING_COLUMNS if column not in recordings.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    unknown = sorted(set(recordings["dataset"]) - set(DATASETS))
    if unknown:
        raise ValueError(f"{path}: unknown datasets {unknown}")
    counts = recordings["dataset"].value_counts()
    wrong = {dataset: int(counts.get(dataset, 0)) for dataset in DATASETS}
    wrong = {dataset: n for dataset, n in wrong.items() if n != RECORDINGS_PER_DATASET}
    if wrong:
        raise ValueError(f"{path}: expected {RECORDINGS_PER_DATASET} recordings, got {wrong}")
    duplicates = recordings.duplicated(["dataset", "file_id"])
    if duplicates.any():
        raise ValueError(
            f"{path}: duplicate file ids {sorted(recordings.loc[duplicates, 'file_id'])}"
        )
    if not recordings["resample_via_hz"].isin(RESAMPLE_VIA_VALUES_HZ).all():
        raise ValueError(f"{path}: resample_via_hz must be one of {RESAMPLE_VIA_VALUES_HZ}")
    recordings["resample_via_hz"] = recordings["resample_via_hz"].astype(int)
    return recordings
