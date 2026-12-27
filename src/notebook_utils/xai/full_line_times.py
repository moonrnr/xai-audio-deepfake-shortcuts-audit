import numpy as np

from main_study_explainer.config import SAMPLE_RATE_HZ
from notebook_utils.xai.speech_bound_times import speech_bound_times


def full_line_times(waveform: np.ndarray, input_samples: int) -> dict[str, list[float]]:
    """Times of the lines of the column "full" (the whole recording, not repeated, not cut).

    Dashed lines once at the start and end of speech; a dash-dotted line ("cut") where the model
    input of the mode original ends, if the recording is longer.

    :param waveform: 1-D array of the whole recording (read_model_input).
    :param input_samples: Length of the model input in the mode original, e.g. 64600.
    :returns: {"start", "end", "repeat" (always empty), "cut"} for draw_speech_bounds.
    """
    times = speech_bound_times(waveform, waveform.size)
    cut = [input_samples / SAMPLE_RATE_HZ] if waveform.size > input_samples else []
    return {**times, "cut": cut}
