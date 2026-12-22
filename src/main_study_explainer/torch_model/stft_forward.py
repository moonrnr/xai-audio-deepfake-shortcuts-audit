from main_study_explainer.config import CENTER, HOP_LENGTH, N_FFT
from main_study_explainer.torch_model.model_score import model_score


def stft_forward(inputs, model, model_name: str, length: int):
    """The common forward function of the three methods: STFT tensor -> sound -> model score.

    (n, 257, frames, 2) -> complex (n, 257, frames) -> torch.istft with the settings of
    config.py (periodic Hann window of N_FFT, HOP_LENGTH, center=True, length = model input) ->
    float32 -> model -> explained score (model_score).

    :param inputs: torch.Tensor of shape (n, 257, frames, 2), float64 (stft_tensor, or the
        changed copies made by captum).
    :param model: Loaded model.
    :param model_name: Key of config.MODELS.
    :param length: Length of the model input in samples.
    :returns: torch.Tensor of shape (n,).
    """
    # imported only here: torch is needed only where a model runs
    import torch

    spectrum = torch.complex(inputs[..., 0], inputs[..., 1])
    window = torch.hann_window(N_FFT, dtype=inputs.dtype, device=inputs.device)
    waveform = torch.istft(
        spectrum, n_fft=N_FFT, hop_length=HOP_LENGTH, window=window, center=CENTER, length=length
    )
    return model_score(model, model_name, waveform.float())
