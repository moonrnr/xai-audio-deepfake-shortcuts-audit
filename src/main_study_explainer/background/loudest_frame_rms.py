import librosa
import numpy as np

from main_study_explainer.config import SAMPLE_RATE_HZ
from xai_audio_deepfake_shortcuts_audit.features.config import FRAME_MS, HOP_MS


def loudest_frame_rms(waveform: np.ndarray) -> float:
    """RMS of the loudest frame of the whole recording, measured as librosa.effects.trim does it
    in find_speech_bounds (librosa.feature.rms, centered frames, zeros at the edges).

    :param waveform: 1-D array of the samples of the whole recording (read_audio).
    :returns: RMS of the loudest frame (FRAME_MS long, every HOP_MS).
    """
    frame_length = int(librosa.time_to_samples(FRAME_MS / 1000, sr=SAMPLE_RATE_HZ))
    hop_length = int(librosa.time_to_samples(HOP_MS / 1000, sr=SAMPLE_RATE_HZ))
    rms = librosa.feature.rms(y=waveform, frame_length=frame_length, hop_length=hop_length)
    return float(rms.max())
