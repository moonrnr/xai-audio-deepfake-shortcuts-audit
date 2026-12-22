import numpy as np


def sonics_crop_or_pad(waveform: np.ndarray, max_len: int) -> np.ndarray:
    """Fixed-length input of SONICS: the authors' AudioDataset.crop_or_pad with
    random_sampling=False, as at evaluation (sonics/utils/dataset.py l. 38-60; test.py l. 88).

    - longer than max_len: one window of max_len samples starting at
      int((len - max_len) / 4 * 3), i.e. at 3/4 of the surplus (not the first max_len samples);
    - shorter: zeros added at the end;
    - exactly max_len: unchanged.

    The window position depends on the length of the recording, so a shortened recording (e.g.
    the trim run) gives a slightly different window.

    :param waveform: 1-D array of the samples.
    :param max_len: Input length, e.g. 80,000 (5 s) or 1,920,000 (120 s) at 16 kHz.
    :returns: 1-D array of max_len samples; for a long or an exactly fitting recording a view of
        waveform (the caller must not change it in place, see sonics_std_normalize).
    """
    audio_len = waveform.shape[0]
    if audio_len < max_len:
        return np.pad(waveform, (0, max_len - audio_len), mode="constant")
    if audio_len > max_len:
        start = int((audio_len - max_len) / 4 * 3)
        return waveform[start : start + max_len]
    return waveform
