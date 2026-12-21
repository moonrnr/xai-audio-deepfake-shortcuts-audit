import numpy as np


def sonics_std_normalize(waveform: np.ndarray) -> np.ndarray:
    """The authors' normalize="std" (sonics/utils/dataset.py l. 75-76): divide by the standard
    deviation of the input, at least 1e-6 (a silent input stays zeros).

    The authors divide in place (`audio /= ...`), on an array read for this one use. Here a new
    array is returned with the same values: sonics_crop_or_pad may return the recording itself or
    a view of it, and an in-place division would change the recording read by the scorer (the
    caller's array must stay as it was read, e.g. in the determinism check).

    :param waveform: 1-D float32 array (sonics_crop_or_pad).
    :returns: New 1-D array, same dtype as the input.
    """
    return waveform / np.maximum(np.std(waveform), 1e-6)
