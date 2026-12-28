from collections.abc import Callable
from functools import partial

from main_study_explainer.torch_model.stft_forward import stft_forward


def make_forward(model, model_name: str, length: int) -> Callable:
    """Forward function for captum: stft_forward with the model, its name and the input length
    filled in, so captum can call it with the input tensor only (forward(inputs)).

    :param model: Loaded model.
    :param model_name: Key of config.MODELS.
    :param length: Length of the model input in samples.
    :returns: forward(inputs) -> explained score of shape (n,).
    """
    return partial(stft_forward, model=model, model_name=model_name, length=length)
