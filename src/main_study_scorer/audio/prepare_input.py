import numpy as np

from main_study_scorer.audio.fit_length import fit_length
from main_study_scorer.audio.sonics_crop_or_pad import sonics_crop_or_pad
from main_study_scorer.audio.sonics_std_normalize import sonics_std_normalize
from main_study_scorer.config import MODELS


def prepare_input(waveform: np.ndarray, mode: str, model_name: str) -> np.ndarray:
    """Model input of one recording, prepared as the authors of the model do at evaluation.

    - SONICS models ("input": "sonics" in config.MODELS): crop or zero-pad to input_samples
      (sonics_crop_or_pad), then divide by the standard deviation (sonics_std_normalize); only
      mode "original";
    - the other models: fit_length, unchanged (cut or repeat in "original", whole recording in
      "full").

    :param waveform: 1-D float32 array of the samples (read_audio).
    :param mode: "original" or "full".
    :param model_name: Key of config.MODELS.
    :returns: The model input (1-D).
    :raises ValueError: If the mode is unknown or not a mode of the model.
    """
    model = MODELS[model_name]
    if model.get("input") == "sonics":
        if mode != "original":
            raise ValueError(f"{model_name} has no mode {mode}")
        return sonics_std_normalize(sonics_crop_or_pad(waveform, model["input_samples"]))
    return fit_length(waveform, mode, model["input_samples"])
