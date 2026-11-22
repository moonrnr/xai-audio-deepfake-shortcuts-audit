from pathlib import Path

import numpy as np

from xai_audio_deepfake_shortcuts_audit.features.config import (
    DB_FLOOR,
    DROP_DB,
    FRAME_MS,
    HOP_MS,
    THRESHOLD_DB,
)
from xai_audio_deepfake_shortcuts_audit.features.measure_bandwidth import measure_bandwidth
from xai_audio_deepfake_shortcuts_audit.features.measure_loudness import measure_loudness
from xai_audio_deepfake_shortcuts_audit.features.measure_silence import measure_silence
from xai_audio_deepfake_shortcuts_audit.features.read_duration import read_duration


def measure_features(waveform: np.ndarray, sample_rate: int, path: str | Path) -> dict:
    """Measure the features of one recording with the functions and settings of stage 2
    (extract_file_features), but on a waveform decoded by audio_modifier (no -ar, no -ac).

    :param waveform: 1-D float32 array of samples of the file at path.
    :param sample_rate: Sample rate in Hz.
    :param path: Audio file the waveform was decoded from; its duration is read from its
        header, as in stage 2.
    :returns: Dictionary with the keys of FEATURE_NAMES in config.py: num_samples,
        duration_s, leading_silence_s_<threshold>dB, trailing_silence_s_<threshold>dB,
        average_loudness_dbfs and bandwidth_hz.
    :raises FileNotFoundError: If the file does not exist.
    :raises ValueError: If a stage 2 function rejects the waveform.
    :raises RuntimeError: If the header of the file cannot be read.
    """
    features = {"num_samples": int(waveform.size)}
    features.update(read_duration(path))
    features.update(measure_silence(waveform, sample_rate, THRESHOLD_DB, FRAME_MS, HOP_MS))
    features.update(measure_loudness(waveform, DB_FLOOR))
    features.update(measure_bandwidth(waveform, sample_rate, DROP_DB, FRAME_MS, HOP_MS))
    return features
