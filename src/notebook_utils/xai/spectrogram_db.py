import numpy as np

from main_study_explainer.spectrogram.compute_stft import compute_stft
from notebook_utils.xai.config import DB_RANGE
from notebook_utils.xai.stft_edges import stft_edges


def spectrogram_db(
    model_input: np.ndarray, frames_per_column: int = 1, reference: np.ndarray | None = None
) -> dict:
    """Spectrogram of the model input in dB, with the STFT of the explainer (compute_stft).

    The power |STFT|^2 is averaged over frames_per_column frames. This is only for display: a
    long input (120 s = 12,001 frames) at full resolution gives a PNG file over 1000 KB; with
    20 frames (0.2 s) per column it stays small. 0 dB = the loudest value (of the reference, if
    given); everything more than DB_RANGE below it gets -DB_RANGE.

    :param model_input: 1-D model input (read_model_input).
    :param frames_per_column: Frames averaged into one column (1 = full resolution).
    :param reference: Other waveform whose loudest value is 0 dB (e.g. the unchanged input, so a
        changed input gets the same scale); None = the model input itself.
    :returns: {"values": (257, columns) in dB, "hz_edges", "s_edges"} (stft_edges).
    """
    power = np.abs(compute_stft(model_input)) ** 2
    n_bins, n_frames = power.shape
    starts = np.arange(0, n_frames, frames_per_column)
    counts = np.diff(np.append(starts, n_frames))
    power = np.add.reduceat(power, starts, axis=1) / counts
    top = power.max() if reference is None else (np.abs(compute_stft(reference)) ** 2).max()
    values = 10 * np.log10(np.maximum(power, 1e-30) / max(top, 1e-30))
    hz_edges, s_edges = stft_edges(n_bins, n_frames, len(model_input), frames_per_column)
    return {"values": np.maximum(values, -DB_RANGE), "hz_edges": hz_edges, "s_edges": s_edges}
