import numpy as np

from main_study_explainer.grid.make_grid import make_grid
from main_study_explainer.methods.grad_cam_edges import grad_cam_edges
from wash_fine_tuning.config import EXPLAINER_MODEL, GRID
from wash_fine_tuning.training.grid_matrices import grid_matrices

# raw Grad-CAM map of AASIST-L at encoder.5 (frequency rows x time columns)
RAW_SHAPE = (23, 29)


def penalty_matrices(model, input_samples: int) -> dict:
    """The grid and its matrices for the penalty: the edges of the coarse Grad-CAM cells come
    from grad_cam_edges of the explainer (Hz edges of the sinc filters of the model, equal time
    steps), the grid is the grid main of the maps of Stages 2 and 3.

    :param model: The loaded model (for the Hz edges of its sinc filters).
    :param input_samples: Length of the model input, 64600 in mode original.
    :returns: {"grid": make_grid, "matrices": grid_matrices}.
    """
    _, hz_edges, s_edges = grad_cam_edges(
        model, EXPLAINER_MODEL, "grad_cam", np.zeros(RAW_SHAPE), input_samples
    )
    grid = make_grid(input_samples, EXPLAINER_MODEL, GRID)
    return {"grid": grid, "matrices": grid_matrices(hz_edges, s_edges, grid)}
