import numpy as np


def identity(waveform: np.ndarray, sample_rate: int) -> np.ndarray:
    """Return the waveform unchanged (read and write without any modification).

    :param waveform: 1-D float32 array of samples.
    :param sample_rate: Sample rate in Hz (not used).
    :returns: The same waveform.
    """
    return waveform
