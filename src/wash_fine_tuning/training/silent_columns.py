import numpy as np

from main_study_explainer.config import SAMPLE_RATE_HZ
from notebook_utils.xai.column_overlap import column_overlap
from notebook_utils.xai.speech_bound_times import speech_bound_times
from notebook_utils.xai.speech_intervals import speech_intervals


def silent_columns(waveform: np.ndarray, input_samples: int, grid: dict) -> np.ndarray:
    """The silent part of every column of the grid for one recording, as in notebooks 19c and 19d
    (mass_table, silence_share): silence = the time before the start and after the end of the
    speech of every copy of a repeated recording; the speech is measured once on the whole
    recording with the settings of trim. Pauses inside the speech are not silence.

    :param waveform: The whole recording (read_audio), 1-D.
    :param input_samples: Length of the model input, e.g. 64600 (mode original).
    :param grid: Grid of make_grid for this input length.
    :returns: One value from 0 (only speech) to 1 (only silence) per grid column.
    """
    end_s = input_samples / SAMPLE_RATE_HZ
    s_edges = np.append(np.asarray(grid["s_edges"][:-1], dtype=float), end_s)
    speech = speech_intervals(speech_bound_times(waveform, input_samples), end_s)
    return 1 - column_overlap(s_edges, speech)
