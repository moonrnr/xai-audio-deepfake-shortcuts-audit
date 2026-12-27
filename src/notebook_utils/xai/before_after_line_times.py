import numpy as np

from main_study_explainer.config import SAMPLE_RATE_HZ
from notebook_utils.xai.speech_bound_times import speech_bound_times


def before_after_line_times(
    waveform: np.ndarray, input_samples: int, is_song: bool, with_speech: bool
) -> dict[str, list[float]]:
    """Times of the lines of one column of the figures before and after the modification.

    - Speech: dotted lines where a short recording starts again (speech_bound_times); with
      with_speech also dashed lines at the start and end of speech in every copy.
    - Songs: no speech lines; one dotted line where the song ends if it is shorter than the
      model input (the rest is zeros).

    :param waveform: 1-D array of the whole recording (read_model_input).
    :param input_samples: Length of the model input in samples.
    :param is_song: True for SONICS.
    :param with_speech: True = also the start and end of speech (only the column before).
    :returns: {"start": [...], "end": [...], "repeat": [...]} for draw_speech_bounds ("repeat" =
        the dotted lines).
    """
    if is_song:
        song_end = [waveform.size / SAMPLE_RATE_HZ] if waveform.size < input_samples else []
        return {"start": [], "end": [], "repeat": song_end}
    times = speech_bound_times(waveform, input_samples)
    return times if with_speech else {**times, "start": [], "end": []}
