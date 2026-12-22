import numpy as np

from main_study_explainer.config import SAMPLE_RATE_HZ
from main_study_explainer.grid.mel_band_edges import mel_band_edges


def grad_cam_edges(model, model_name: str, map_name: str, raw: np.ndarray, input_samples: int):
    """Coarse Grad-CAM map with the edges of its cells, ready for coarse_to_grid.

    - time: equal steps over the model input (linspace(0, duration, steps + 1)), for every model;
    - aasist (23 x 29): row r = sinc filters 3r..3r+2 (max-pooled by 3), Hz edges
      model.conv_time.mel[3r] and [3r + 3]; filter 69 is dropped by the pooling, so the rows end
      at mel[69] (7,692 Hz);
    - rawnet2 (29,): time only;
    - wav2vec (42 x 67): the rows are groups of learned features, not frequencies: averaged over
      the rows -> time only;
    - sonics grad_cam_time (tokens,): time only; grad_cam_frequency (128,): mel bands of the
      model's config (mel_band_edges), frequency only; the config must have one token per mel
      band (input_shape[0] == n_mels).

    :param model: Loaded model (for the AASIST filter edges and the SONICS mel settings).
    :param model_name: Key of config.MODELS.
    :param map_name: Key of config.GRAD_CAM_LAYERS[model_name].
    :param raw: Raw map of grad_cam_map.
    :param input_samples: Length of the model input in samples.
    :returns: (values of shape (frequency cells or 1, time cells or 1), Hz edges or None,
        seconds edges or None).
    :raises ValueError: If the SONICS config does not have one spectral token per mel band.
    """
    duration = input_samples / SAMPLE_RATE_HZ
    if map_name == "grad_cam_frequency":
        mel = model.config.melspec
        if model.input_shape[0] != mel.n_mels or raw.shape[0] != mel.n_mels:
            raise ValueError(f"expected {mel.n_mels} mel bands, got {raw.shape[0]} tokens")
        return raw[:, None], mel_band_edges(mel.f_min, mel.f_max, mel.n_mels), None
    if model_name == "aasist":
        hz_edges = np.asarray(model.conv_time.mel)[0 : 3 * raw.shape[0] + 1 : 3]
        return raw, hz_edges, np.linspace(0, duration, raw.shape[1] + 1)
    if raw.ndim == 2:  # wav2vec: average over the 42 rows of learned features
        raw = raw.mean(axis=0)
    return raw[None, :], None, np.linspace(0, duration, raw.shape[0] + 1)
