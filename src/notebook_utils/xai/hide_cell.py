import numpy as np

from main_study_explainer.grid.make_grid import make_grid
from main_study_explainer.grid.replace_cell import replace_cell
from main_study_explainer.spectrogram.compute_stft import compute_stft
from main_study_explainer.spectrogram.invert_stft import invert_stft


def hide_cell(
    model_input: np.ndarray,
    background: np.ndarray,
    model_name: str,
    row: int,
    column: int,
    grid_name: str = "main",
) -> np.ndarray:
    """The model input with one grid cell hidden, as the model gets it in occlusion.

    The cell of the STFT gets the values of the same cell of the background, and the STFT is
    turned back into sound (the same steps as the explainer, without a model).

    :param model_input: 1-D model input (read_model_input).
    :param background: Background of the same length (make_background: zeros or noise).
    :param model_name: Key of config.MODELS (sonics_120s has longer cells).
    :param row: Row of the cell (frequency band, 0 = lowest).
    :param column: Column of the cell (time step, 0 = first).
    :param grid_name: "main" or "fine".
    :returns: 1-D waveform with the length of the model input.
    """
    grid = make_grid(len(model_input), model_name, grid_name)
    stft = replace_cell(compute_stft(model_input), compute_stft(background), grid, row, column)
    return invert_stft(stft, len(model_input))
