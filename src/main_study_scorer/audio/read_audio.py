from pathlib import Path

import numpy as np
import soundfile as sf

from main_study_scorer.config import SAMPLE_RATE_HZ


def read_audio(path: str | Path) -> np.ndarray:
    """Read a WAV float file as it is: 16 kHz mono, no resampling, no normalisation.

    :param path: Path of the WAV file.
    :returns: 1-D float32 array of the samples.
    :raises ValueError: If the file is not SAMPLE_RATE_HZ, not mono or empty.
    """
    path = Path(path)
    waveform, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    if sample_rate != SAMPLE_RATE_HZ:
        raise ValueError(f"{path}: expected {SAMPLE_RATE_HZ} Hz, got {sample_rate} Hz")
    if waveform.shape[1] != 1:
        raise ValueError(f"{path}: expected mono audio, got {waveform.shape[1]} channels")
    if waveform.shape[0] == 0:
        raise ValueError(f"{path}: the file has no samples")
    return waveform[:, 0]
