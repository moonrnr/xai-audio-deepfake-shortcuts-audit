from pathlib import Path

import pandas as pd

from wash_fine_tuning.config import INPUT_SAMPLES
from wash_fine_tuning.training.batch_arrays import batch_arrays
from wash_fine_tuning.training.equal_share import equal_share


def measurement_data(recordings: pd.DataFrame, audio_dir: str | Path, grid: dict) -> dict:
    """The recordings of the measurement in memory, read once: the model inputs with silence
    (identity) with their silent columns and equal shares (computed once), and without silence
    (trim_both).

    :param recordings: train_recordings of the measurement list (subset dev).
    :param audio_dir: Folder with <dataset>/<version>/<file_id>.wav.
    :param grid: Grid of the penalty (penalty_matrices).
    :returns: {"recordings", "with", "silent", "equal_share" (0-1), "without"}.
    """
    with_silence = batch_arrays(recordings, audio_dir, grid)
    without = batch_arrays(recordings, audio_dir, grid, with_silent=False, version="trim_both")
    return {
        "recordings": recordings.reset_index(drop=True),
        "with": with_silence["inputs"],
        "silent": with_silence["silent"],
        "equal_share": equal_share(with_silence["silent"], grid, INPUT_SAMPLES),
        "without": without["inputs"],
    }
