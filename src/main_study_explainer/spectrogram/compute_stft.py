import librosa
import numpy as np

from main_study_explainer.config import CENTER, HOP_LENGTH, N_FFT, PAD_MODE, WINDOW


def compute_stft(waveform: np.ndarray) -> np.ndarray:
    """Complex STFT of a waveform with the settings of config.py.

    :param waveform: 1-D array of the samples (computed as float64).
    :returns: Complex128 array of shape (N_FFT // 2 + 1, frames) = (257, 1 + len // HOP_LENGTH).
    """
    return librosa.stft(
        np.asarray(waveform, dtype=np.float64),
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        window=WINDOW,
        center=CENTER,
        pad_mode=PAD_MODE,
    )
