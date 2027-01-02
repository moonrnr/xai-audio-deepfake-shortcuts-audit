import numpy as np

from main_study_explainer.config import SAMPLE_RATE_HZ


def equal_share(silent: np.ndarray, grid: dict, input_samples: int) -> np.ndarray:
    """Equal share of every recording (0 to 1): the silence share of a map with the same
    importance everywhere, i.e. the part of the time of the model input that is silent. The same
    definition as in notebooks 19c and 19d (mass_table: 1 - column_overlap([0, end], speech)),
    here from the silent columns: their silent parts weighted by the length of the columns.

    :param silent: silent_columns of the recordings, (recordings, grid columns) or (grid columns,).
    :param grid: Grid of the penalty (penalty_matrices).
    :param input_samples: Length of the model input, 64600 in mode original.
    :returns: One value per recording (or one value).
    """
    end_s = input_samples / SAMPLE_RATE_HZ
    widths = np.diff(np.append(np.asarray(grid["s_edges"][:-1], dtype=float), end_s))
    return (np.asarray(silent) * widths).sum(axis=-1) / end_s
