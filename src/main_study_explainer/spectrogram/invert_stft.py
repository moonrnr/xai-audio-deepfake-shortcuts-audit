import librosa
import numpy as np

from main_study_explainer.config import CENTER, HOP_LENGTH, N_FFT, WINDOW


def invert_stft(stft: np.ndarray, length: int) -> np.ndarray:
    """Waveform of a complex STFT of compute_stft (inverse STFT, same settings).

    :param stft: Complex array of shape (257, frames).
    :param length: Wanted length in samples (the length of the waveform before compute_stft).
    :returns: 1-D float64 array of length samples.
    """
    return librosa.istft(
        np.asarray(stft, dtype=np.complex128),
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        window=WINDOW,
        center=CENTER,
        length=length,
    )
