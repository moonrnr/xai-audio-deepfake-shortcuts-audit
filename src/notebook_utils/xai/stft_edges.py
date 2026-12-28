import numpy as np

from main_study_explainer.config import HOP_LENGTH, N_FFT, SAMPLE_RATE_HZ
from notebook_utils.xai.config import MAX_HZ


def stft_edges(
    n_bins: int, n_frames: int, input_samples: int, frames_per_column: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    """Edges of the cells of an STFT-shaped array (spectrogram, raw IG result) for pcolormesh.

    Bin k is centred at k * 31.25 Hz and frame t at t * 10 ms (compute_stft, center=True), so
    the edges lie half a bin or frame before the centres. They are clipped to 0-MAX_HZ and to
    0-end of the input. With frames_per_column > 1, one column covers that many frames (the
    last column may cover fewer).

    :param n_bins: Number of frequency bins (257).
    :param n_frames: Number of frames, e.g. 404.
    :param input_samples: Length of the model input in samples.
    :param frames_per_column: Frames per column of the drawn array.
    :returns: (n_bins + 1 edges in Hz, number of columns + 1 edges in seconds).
    """
    hz_edges = (np.arange(n_bins + 1) - 0.5) * SAMPLE_RATE_HZ / N_FFT
    first_frames = np.append(np.arange(0, n_frames, frames_per_column), n_frames)
    s_edges = (first_frames - 0.5) * HOP_LENGTH / SAMPLE_RATE_HZ
    return np.clip(hz_edges, 0, MAX_HZ), np.clip(s_edges, 0, input_samples / SAMPLE_RATE_HZ)
