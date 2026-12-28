import numpy as np

from main_study_explainer.config import MODELS
from main_study_explainer.grid.make_grid import make_grid
from main_study_explainer.maps.random_map import random_map


def random_grid_map(model_name: str, text: str, grid_name: str = "main") -> dict:
    """A random map on the common grid of a model, in the form of read_map.

    The values are random_map of the explainer (between 0 and 1, so only plus); the same text
    always gives the same map, another text another map (e.g. "LA_E_8983191_7").

    :param model_name: Key of config.MODELS (gives the length of the input and the grid).
    :param text: Text for the seed, e.g. the file_id or the file_id and a number.
    :param grid_name: "main" or "fine".
    :returns: {"values": (rows, columns), "hz_edges": rows + 1, "s_edges": columns + 1}.
    """
    grid = make_grid(MODELS[model_name]["input_samples"], model_name, grid_name)
    return {
        "values": random_map(grid, text),
        "hz_edges": np.asarray(grid["hz_edges"], dtype=float),
        "s_edges": np.asarray(grid["s_edges"], dtype=float),
    }
