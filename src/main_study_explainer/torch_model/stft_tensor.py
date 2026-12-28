import numpy as np


def stft_tensor(stft: np.ndarray, device: str):
    """Complex STFT as the input tensor of the methods: real and imaginary part in the last
    dimension, a batch of one.

    :param stft: Complex array of shape (257, frames) (compute_stft).
    :param device: "cuda" or "cpu".
    :returns: torch.Tensor of shape (1, 257, frames, 2), float64, on device.
    """
    # imported only here: torch is needed only where a model runs
    import torch

    parts = np.stack([stft.real, stft.imag], axis=-1).astype(np.float64)
    return torch.from_numpy(parts)[None].to(device)
