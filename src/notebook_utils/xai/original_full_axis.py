from main_study_explainer.config import SAMPLE_RATE_HZ
from notebook_utils.xai.config import NO_DATA_MIN_S


def original_full_axis(n_samples: int, input_samples: int) -> dict:
    """The common time axis of both columns of notebooks 17a-17d (original left, full right).

    The axis goes to the end of the input of the mode original (4.04 s) or to the end of the
    recording, if it is longer. The part of the axis without data: right for a short recording
    (from its end to 4.04 s), left for a long one (from 4.04 s to its end). A part shorter than
    NO_DATA_MIN_S (one cell) is left out.

    :param n_samples: Length of the whole recording in samples.
    :param input_samples: Length of the model input in the mode original, e.g. 64600.
    :returns: {"end": end of the axis in seconds, "no_data": [left, right]}; each one (start, end)
        in seconds or None.
    """
    recording_s = n_samples / SAMPLE_RATE_HZ
    input_s = input_samples / SAMPLE_RATE_HZ
    end = max(recording_s, input_s)
    no_data = [None, None]
    if end - min(recording_s, input_s) >= NO_DATA_MIN_S:
        if recording_s < input_s:
            no_data[1] = (recording_s, input_s)
        else:
            no_data[0] = (input_s, recording_s)
    return {"end": end, "no_data": no_data}
