from pathlib import Path

import pandas as pd

from wash_fine_tuning.training.batch_arrays import batch_arrays


def measurement_data(recordings: pd.DataFrame, audio_dir: str | Path, grid: dict) -> dict:
    """The recordings of the measurement in memory, read once: the model inputs with silence
    (identity) with their silent columns, and without silence (trim_both).

    :param recordings: train_recordings of the measurement list (subset dev).
    :param audio_dir: Folder with <dataset>/<version>/<file_id>.wav.
    :param grid: Grid of the penalty (penalty_matrices).
    :returns: {"recordings", "with", "silent", "without"}.
    """
    with_silence = batch_arrays(recordings, audio_dir, grid)
    without = batch_arrays(recordings, audio_dir, grid, with_silent=False, version="trim_both")
    return {
        "recordings": recordings.reset_index(drop=True),
        "with": with_silence["inputs"],
        "silent": with_silence["silent"],
        "without": without["inputs"],
    }
