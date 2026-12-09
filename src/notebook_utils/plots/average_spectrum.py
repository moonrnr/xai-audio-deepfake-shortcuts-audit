import numpy as np
import scipy.signal

from xai_audio_deepfake_shortcuts_audit.features.config import FRAME_MS, HOP_MS


def average_spectrum(waveform: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    """Average power spectrum of a recording, with the frames of the stage 2 bandwidth
    measurement (FRAME_MS, HOP_MS).

    :param waveform: 1-D float32 array of samples.
    :param sample_rate: Sample rate in Hz.
    :returns: Frequencies in Hz and the average power at each frequency.
    """
    frame_length = int(FRAME_MS / 1000 * sample_rate)
    hop_length = int(HOP_MS / 1000 * sample_rate)
    return scipy.signal.welch(
        waveform.astype(np.float64),
        fs=sample_rate,
        nperseg=frame_length,
        noverlap=frame_length - hop_length,
    )
