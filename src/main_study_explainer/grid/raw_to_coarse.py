import numpy as np

from main_study_explainer.config import SAMPLE_RATE_HZ


def raw_to_coarse(raw: dict, input_samples: int):
    """Saved raw Grad-CAM result (.npz of --save-raw) as a coarse map with the edges of its
    cells, ready for coarse_to_grid: the same values and edges as grad_cam_edges, without the
    model.

    - 2-D with "hz_edges" (aasist): frequency x time;
    - 2-D without "hz_edges" (wav2vec): rows of learned features, averaged -> time only;
    - 1-D with "hz_edges" (SONICS grad_cam_frequency): frequency only;
    - 1-D without "hz_edges" (rawnet2, SONICS grad_cam_time): time only.
    Time edges are equal steps over the model input (computed again, as in grad_cam_edges); Hz
    edges come from the file (float32).

    :param raw: read_raw / np.load of the .npz ("raw" and the saved edges).
    :param input_samples: Length of the model input in samples.
    :returns: (values of shape (frequency cells or 1, time cells or 1), Hz edges or None,
        seconds edges or None).
    """
    values = np.asarray(raw["raw"], dtype=float)
    hz_edges = np.asarray(raw["hz_edges"], dtype=float) if "hz_edges" in raw else None
    duration = input_samples / SAMPLE_RATE_HZ
    if values.ndim == 1 and hz_edges is not None:
        return values[:, None], hz_edges, None
    if values.ndim == 2 and hz_edges is None:
        values = values.mean(axis=0)
    if values.ndim == 1:
        values = values[None, :]
    return values, hz_edges, np.linspace(0, duration, values.shape[1] + 1)
