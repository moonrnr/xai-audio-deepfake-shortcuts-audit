import numpy as np

from main_study_explainer.config import MODELS
from main_study_scorer.audio.sonics_crop_or_pad import sonics_crop_or_pad


def input_divisor(waveform: np.ndarray, model_name: str) -> float:
    """The number by which prepare_input divides the recording.

    SONICS models: the standard deviation of the cropped / padded window, at least 1e-6 (the same
    rule as sonics_std_normalize); the speech models: 1.0 (no division).

    :param waveform: 1-D float32 array of the whole recording (read_audio).
    :param model_name: Key of config.MODELS.
    :returns: The divisor.
    """
    model = MODELS[model_name]
    if model.get("input") != "sonics":
        return 1.0
    window = sonics_crop_or_pad(waveform, model["input_samples"])
    return float(np.maximum(np.std(window), 1e-6))
