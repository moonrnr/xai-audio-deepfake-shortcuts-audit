import numpy as np

from main_study_explainer.spectrogram.compute_stft import compute_stft
from notebook_utils.xai.spectrogram_db import spectrogram_db


def before_after_spectrograms(inputs: list[np.ndarray], frames_per_column: int = 1) -> list[dict]:
    """Spectrograms of the model input before and after the modification, on one dB scale.

    0 dB = the loudest value of both inputs, so both columns can be compared. This matters for
    SONICS: it divides the input by its standard deviation, so after the high frequencies are
    removed the input can be louder than before.

    :param inputs: Model inputs (read_model_input), e.g. [before, after].
    :param frames_per_column: Frames averaged into one column (spectrogram_db).
    :returns: One spectrogram_db per input, in the same order.
    """
    loudest = max(inputs, key=lambda model_input: (np.abs(compute_stft(model_input)) ** 2).max())
    return [
        spectrogram_db(model_input, frames_per_column, reference=loudest) for model_input in inputs
    ]
