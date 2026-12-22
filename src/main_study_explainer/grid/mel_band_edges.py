import numpy as np


def mel_band_edges(f_min: float, f_max: float, n_mels: int) -> np.ndarray:
    """Edges in Hz of the mel bands of a mel spectrogram (HTK mel scale, the default of
    torchaudio.transforms.MelSpectrogram used by SONICS).

    The n_mels + 2 mel points are equally spaced in mel between f_min and f_max; band k has its
    centre at point k + 1. The edge between two bands is the middle (in mel) between their
    centres, so the bands touch and do not overlap.

    :param f_min: Lowest frequency of the mel filters in Hz (SONICS: 20).
    :param f_max: Highest frequency in Hz (SONICS: 8000).
    :param n_mels: Number of mel bands (SONICS: 128).
    :returns: n_mels + 1 edges in Hz, from low to high.
    """
    mel_min = 2595.0 * np.log10(1.0 + f_min / 700.0)
    mel_max = 2595.0 * np.log10(1.0 + f_max / 700.0)
    points = np.linspace(mel_min, mel_max, n_mels + 2)
    edges = (points[:-1] + points[1:]) / 2
    return 700.0 * (10.0 ** (edges / 2595.0) - 1.0)
