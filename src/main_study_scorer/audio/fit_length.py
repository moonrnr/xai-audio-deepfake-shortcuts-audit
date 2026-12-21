import numpy as np


def fit_length(waveform: np.ndarray, mode: str, input_samples: int) -> np.ndarray:
    """Model input of one mode.

    - "original": the authors' pad() (aasist data_utils.py l. 39-46; the same code in RawNet2,
      LA/Baseline-RawNet2/data_utils.py l. 42-49, and in SSL_Anti-spoofing, data_utils_SSL.py
      l. 47-54): the first input_samples samples of a long recording, a short one repeated and
      cut to input_samples;
    - "full": the whole recording, no cut, no repeat.

    :param waveform: 1-D array of the samples.
    :param mode: "original" or "full".
    :param input_samples: Input length of mode "original", e.g. 64600 for AASIST.
    :returns: The model input (1-D).
    :raises ValueError: If the mode is unknown.
    """
    if mode == "full":
        return waveform
    if mode != "original":
        raise ValueError(f"unknown mode: {mode}")
    if waveform.size >= input_samples:
        return waveform[:input_samples]
    num_repeats = int(input_samples / waveform.size) + 1
    return np.tile(waveform, num_repeats)[:input_samples]
