import math

from main_study_explainer.config import GRIDS, HOP_LENGTH, N_FFT, SAMPLE_RATE_HZ, TIME_FACTOR


def make_grid(input_samples: int, model_name: str, grid_name: str) -> dict:
    """Edges of the cells of one grid for a model input of input_samples samples.

    Rows are frequency bands from low to high, columns are time steps. A cell is
    bin_edges[row]:bin_edges[row + 1] x frame_edges[column]:frame_edges[column + 1] of the STFT
    (compute_stft). The Nyquist bin belongs to the last band; the frames after the last full
    time step belong to the last column.

    :param input_samples: Length of the model input in samples, e.g. 64600.
    :param model_name: Key of config.MODELS (sonics_120s has 10 times longer cells).
    :param grid_name: Key of config.GRIDS ("main" or "fine").
    :returns: Dict with bin_edges and frame_edges (lists of int, rows + 1 and columns + 1
        values) and hz_edges and s_edges (the same edges in Hz and seconds).
    :raises ValueError: If a cell is not a whole number of bins, frames or samples.
    """
    cell_s = GRIDS[grid_name]["cell_s"] * TIME_FACTOR.get(model_name, 1)
    bin_hz = SAMPLE_RATE_HZ / N_FFT
    sizes = {
        "bins": GRIDS[grid_name]["cell_hz"] / bin_hz,
        "frames": cell_s * SAMPLE_RATE_HZ / HOP_LENGTH,
    }
    if any(abs(size - round(size)) > 1e-9 for size in sizes.values()):
        raise ValueError(f"grid {grid_name}: a cell is not a whole number of bins and frames")
    bins_per_cell = round(sizes["bins"])
    frames_per_cell = round(sizes["frames"])

    n_bins = N_FFT // 2 + 1
    n_frames = 1 + input_samples // HOP_LENGTH
    rows = (n_bins - 1) // bins_per_cell
    columns = math.ceil(input_samples / (frames_per_cell * HOP_LENGTH))

    bin_edges = [row * bins_per_cell for row in range(rows)] + [n_bins]
    frame_edges = [column * frames_per_cell for column in range(columns)] + [n_frames]
    return {
        "bin_edges": bin_edges,
        "frame_edges": frame_edges,
        "hz_edges": [edge * bin_hz for edge in bin_edges[:-1]] + [SAMPLE_RATE_HZ / 2],
        "s_edges": [column * cell_s for column in range(columns)]
        + [input_samples / SAMPLE_RATE_HZ],
    }
