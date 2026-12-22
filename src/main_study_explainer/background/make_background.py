import numpy as np

from main_study_explainer.background.input_divisor import input_divisor
from main_study_explainer.background.loudest_frame_rms import loudest_frame_rms
from main_study_explainer.config import NOISE_LEVEL_DB, RANDOM_STATE
from main_study_scorer.audio.prepare_input import prepare_input


def make_background(waveform: np.ndarray, mode: str, model_name: str, kind: str) -> np.ndarray:
    """Background waveform with the length of the model input.

    - "zeros": only zeros;
    - "noise": white Gaussian noise, drawn with RANDOM_STATE for the full length of the model
      input (so it does not repeat when a short recording is repeated), scaled to an RMS of
      loudest_frame_rms * 10 ** (NOISE_LEVEL_DB / 20) and divided by input_divisor (SONICS).

    :param waveform: 1-D float32 array of the whole recording (read_audio).
    :param mode: "original" or "full" (as in prepare_input).
    :param model_name: Key of config.MODELS.
    :param kind: "zeros" or "noise".
    :returns: 1-D float64 array of len(prepare_input(waveform, mode, model_name)) samples.
    :raises ValueError: If the recording has only zeros or the kind is unknown.
    """
    if not np.any(waveform):
        raise ValueError("the recording has only zeros")
    length = len(prepare_input(waveform, mode, model_name))
    if kind == "zeros":
        return np.zeros(length)
    if kind != "noise":
        raise ValueError(f"unknown background: {kind}")
    noise = np.random.default_rng(RANDOM_STATE).standard_normal(length)
    target_rms = loudest_frame_rms(waveform) * 10 ** (NOISE_LEVEL_DB / 20)
    noise = noise * target_rms / np.sqrt(np.mean(noise**2))
    return noise / input_divisor(waveform, model_name)
