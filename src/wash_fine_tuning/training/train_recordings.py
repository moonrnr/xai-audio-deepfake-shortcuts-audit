from pathlib import Path

import numpy as np
import pandas as pd

from main_study_runner.recordings.select_recordings import select_recordings
from wash_fine_tuning.config import LABEL_INDEX, TRAIN_SUBSET
from wash_fine_tuning.inputs.read_recordings import read_recordings


def train_recordings(
    path: str | Path, limit: int | None, subset: str = TRAIN_SUBSET
) -> pd.DataFrame:
    """The recordings of a training (or of its measurement): the list (read_recordings), only
    recordings of one subset, with a limit the first N per dataset and label.

    :param path: List of notebook 19a with the column subset (e.g. train_5160.csv).
    :param limit: Recordings per dataset and label, or None for all.
    :param subset: "train" for the training, "dev" for the measurement (config.MEASURE_SUBSET).
    :returns: The recordings in the order of the list, index 0, 1, ...
    :raises ValueError: If the list has no column subset or a recording of another subset.
    """
    recordings = read_recordings(path)
    if "subset" not in recordings.columns:
        raise ValueError(f"{path}: no column subset")
    other = sorted(set(recordings["subset"]) - {subset})
    if other:
        raise ValueError(f"{path}: only the subset {subset} can be used here, found {other}")
    return select_recordings(recordings, list(dict.fromkeys(recordings["dataset"])), limit)


def label_targets(labels) -> np.ndarray:
    """Classes of the cross-entropy: spoof = 0, bona fide = 1, the order of the outputs of the
    model (config.LABEL_INDEX)."""
    return np.array([LABEL_INDEX[label] for label in labels], dtype=np.int64)
