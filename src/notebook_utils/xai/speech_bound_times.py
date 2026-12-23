import numpy as np

from main_study_explainer.config import SAMPLE_RATE_HZ
from xai_audio_deepfake_shortcuts_audit.audio.find_speech_bounds import find_speech_bounds
from xai_audio_deepfake_shortcuts_audit.features.config import FRAME_MS, HOP_MS, THRESHOLD_DB


def speech_bound_times(waveform: np.ndarray, input_samples: int) -> dict[str, list[float]]:
    """Where the speech starts and ends in the model input, in seconds.

    The bounds are measured once on the whole recording with the settings of trim
    (find_speech_bounds, THRESHOLD_DB, FRAME_MS, HOP_MS). A recording shorter than the input is
    repeated (fit_length), so copy k starts at k * len(waveform) and has its own start and end.
    Times after the end of the input are left out (e.g. the end of the last, cut copy).

    :param waveform: 1-D array of the whole recording (read_audio).
    :param input_samples: Length of the model input in samples, e.g. 64600.
    :returns: {"start": [...], "end": [...], "repeat": [...]}; "repeat" = where a copy begins
        (empty if the recording is not repeated).
    """
    start, end = find_speech_bounds(waveform, SAMPLE_RATE_HZ, FRAME_MS, HOP_MS, THRESHOLD_DB)
    offsets = range(0, input_samples, waveform.size)
    return {
        "start": [(k + start) / SAMPLE_RATE_HZ for k in offsets if k + start < input_samples],
        "end": [(k + end) / SAMPLE_RATE_HZ for k in offsets if k + end <= input_samples],
        "repeat": [k / SAMPLE_RATE_HZ for k in offsets if k > 0],
    }
